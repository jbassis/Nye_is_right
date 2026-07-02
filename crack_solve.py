from importlib import reload
import sys
import numpy as np
from scipy.interpolate import interp1d # This is used for bed topography


import make_mesh
reload(make_mesh)
from make_mesh import *

from dolfin import *
from ufl import nabla_div
from ufl import avg, conditional, lt,gt, jump
import ufl


import logging
logging.getLogger('FFC').setLevel(logging.ERROR)
logging.getLogger('UFL').setLevel(logging.ERROR)
parameters['ghost_mode']='shared_facet'

def solve_viscous(mesh,strain_rate,surf,bot,length,B,tol,u_k=None,dt_step=86400,stress_bc=False,water_bc=False):
    # Define density of ice, ocean water and gravity
    rho_i = 910.0  #kg/m^3
    rho_w = 1020.0 # kg/m^3
    g = 9.81 # m/s^2

    # Need to define displacement at left and right boundaries based on the stability number
    coords = mesh.coordinates()
    left_disp =  -0.5*strain_rate*length
    right_disp =  0.5*strain_rate*length

   
    
    txx = 2*B*strain_rate**(1/3)
    S0=rho_i*g*(1-rho_i/rho_w)*(surf-bot)/(2*txx)


    # Define mixed-order Taylor hood function space
    degree = 2
    scalar_el = FiniteElement("CG", mesh.ufl_cell(), degree) 
    vector_el = VectorElement("CG", mesh.ufl_cell(), degree+1)
    V = VectorFunctionSpace(mesh, "CG", degree+1)     
    system_el = MixedElement([scalar_el, vector_el])
    system = FunctionSpace(mesh, system_el) 
    vector2 = VectorFunctionSpace(mesh, "CG", degree+1)
    scalar1 = FunctionSpace(mesh, "CG", degree)



    boundaries = MeshFunction("size_t", mesh, mesh.topology().dim() - 1)
    boundaries.set_all(0)




    water_pressure = Expression(("A*(sea_level - x[1])*(x[1]<sea_level)"), A=rho_w * g,
            sea_level=0,degree=degree)

    # Define body force (gravity)
    #rho_g = 10.0 # Density times gravity
    f = Constant((0.0, -Constant(rho_i*g)))

    # Define strain and stress
    def epsilon(u):
        return 0.5*(nabla_grad(u) + nabla_grad(u).T)
    
    def visc(u):
        n = 3
        eps = 0.5*(nabla_grad(u) + nabla_grad(u).T)
        exx = eps[0,0]
        exz = eps[0,1]
        ezz = eps[1,1]
        eff_strain_rate = sqrt(exx**2+exz**2)
        return B/2*(Constant(1e-16)**2+eff_strain_rate)**(1/n-1)



    # Define trial and test functions
    (q,v) = TestFunctions(system)
    (p, u) = TrialFunctions(system)

    # We need a subdomain data object to mark the boundary
    boundaries = MeshFunction("size_t", mesh, mesh.topology().dim() - 1)
    boundaries.set_all(0)

     # Mark Bottom.  Need to do this first 
    class Bottom(SubDomain):
        def inside(self, x, on_boundary):
            "Defines boundaries of right subdomain."
            return on_boundary and x[1]<=0
    GAMMA_1 = Bottom()
    GAMMA_1.mark(boundaries, 1,check_midpoint=False)

    class Top(SubDomain):
        def inside(self, x, on_boundary):
            "Defines boundaries of right subdomain."
            return on_boundary and x[1]>0
    GAMMA_2 = Top()
    GAMMA_2.mark(boundaries, 2,check_midpoint=False)

    class Left(SubDomain):
        def inside(self, x, on_boundary):
            "Defines boundaries of left subdomain."
            return on_boundary and near(x[0], 0, tol)

    GAMMA_3 = Left()
    GAMMA_3.mark(boundaries, 3,check_midpoint=False)

    #GAMMA_3 = Left()
    #GAMMA_3.mark(boundaries, 4,check_midpoint=False)

    # Mark right velocity boundary condition
    class Right(SubDomain):
        def inside(self, x, on_boundary):
            "Defines boundaries of right subdomain."
            return on_boundary and on_boundary and near(x[0], length, tol)
        
    GAMMA_4 = Right()
    GAMMA_4.mark(boundaries, 4,check_midpoint=False)


    # If we want to constrain the bed to avoid flexure and uplift . . .
    class Bed(SubDomain):
        def inside(self, x, on_boundary):
            "Defines boundaries of right subdomain."
            return on_boundary and near(x[1], bot, tol)
    
    #GAMMA_5 = Bed()
    #GAMMA_5.mark(boundaries, 5,check_midpoint=False)




    if stress_bc==False:
        bc_left = DirichletBC(system.sub(1).sub(0), Constant(left_disp), boundaries, 3)
        bc_right = DirichletBC(system.sub(1).sub(0), Constant(right_disp), boundaries, 4)
    else:
        bc_left = DirichletBC(system.sub(1).sub(0), Constant(0.0), boundaries, 3)
        
    bc_bot = DirichletBC(system.sub(1).sub(1), Constant(0.0), boundaries, 5)
    
    
    #bcs = [bc_left,bc_right,bc_bot]
    if stress_bc==False:
        bcs = [bc_left,bc_right]
    else:
        bcs = [bc_left]






    
    ds = Measure('ds', domain=mesh, subdomain_data=boundaries)

    # Define the variational problem 
    N = FacetNormal(mesh)
    normE = as_vector([N[0], N[1]])

    z_vector = interpolate(Constant((0.0, 1.0)), vector2) # Vertical vector pointing upwards
    below_sea_level=Expression("x[1]<=sea_level",sea_level=0,degree=degree)
    above_sea_level=Expression("x[1]>sea_level",sea_level=0,degree=degree)
    water_pressure = Expression(("A*(sea_level - x[1])*(x[1]<sea_level)"), A=rho_w * g,
           sea_level=0,degree=degree) # Water pressure
    ice_pressure = Expression("(A*(surf-x[1])-2*txx)",A=rho_i*g,surf=surf,H=surf-bot,txx=txx,degree=degree)

    if water_bc==True:
        ice_pressure = water_pressure

    u_old = Function(vector2)
    if u_k==None:
        u_k = Function(vector2)
    #dt_step = Constant(86400.0*1e4)
    #dt_step = Constant(1E-6)
    #gamma = Constant(1e12)
    #delta_u = dot(u_k,normE)
    #contact_penalty = inner(gamma * avg(conditional(lt(delta_u, 0), sqrt(delta_u**2), 0))*avg(u),avg(v)) * ds(2)
    u_n = dot(u_k,normE)
    

    penetration = conditional(gt(u_n, 0), 0, 1)*dot(u,normE)
    pressure = Constant(1e32)* penetration

    gap = dot(u_k, N)
    def uneg(x):
        return conditional(lt(x, 0), x, 0)
    pressure_val = -Constant(1e13) * uneg(-gap)
    
    L = inner(Constant(rho_i)*(u-u_old)/Constant(dt_step),v)*dx \
                + inner(2*visc(u_k)*epsilon(u), epsilon(v))*dx \
                - inner(nabla_div(v), p)*dx \
                + inner(nabla_div(u), q)*dx \
                + inner(water_pressure*normE, v)*ds(1) \
                - inner(f, v)*dx \
                - inner(Constant(1.0)*(rho_w-rho_i)*Constant(dt_step)*g*N[1]*dot(u,z_vector)*z_vector, v)*ds(1) \
                + inner(Constant(1.0)*(rho_i)*g*N[1]*Constant(dt_step)*dot(u,z_vector)*z_vector, v)*ds(2)\
                + inner(ice_pressure*normE, v)*ds(4) \
                - inner(Constant(0.0)*(rho_w)*g*(N[1])*Constant(dt_step)*dot(u,z_vector)*z_vector, v)*ds(1)
    
    #L = inner(Constant(rho_i)*(u-u_old)/dt_step,v)*dx \
    #         + inner(2*visc(u_k)*epsilon(u), epsilon(v))*dx \
    #         - inner(nabla_div(v), p)*dx \
    #         + inner(nabla_div(u), q)*dx \
    #         + inner(water_pressure*normE, v)*ds(1) \
    #         + inner(rho_w*g*dot((dt_step*u)*(np.abs(N[1])), z_vector)*z_vector, v)*ds(1) \
    #         - inner(f, v)*dx \


    # Solve the problem
    w = Function(system)
    problem = LinearVariationalProblem(lhs(L), rhs(L), w, bcs)
    solver = LinearVariationalSolver(problem)
    w = Function(system)
    problem = LinearVariationalProblem(lhs(L), rhs(L), w, bcs)
    solver = LinearVariationalSolver(problem)
    for i in range(25):
        solver.solve()
        pres, u = w.split(deepcopy=True)
        du = u.vector().get_local()-u_k.vector().get_local()
        err = np.linalg.norm(du)
        err_rel = err/norm(u)
        print('iteration',i,err,err_rel)
        u_k.assign(u)
        if err<1e-8:
            break
        
    #pres, u = w.split(deepcopy=True)
    #problem = LinearVariationalProblem(lhs(L), rhs(L), w, bcs)
    #solver = LinearVariationalSolver(problem)
    #solver.solve()
    epsilon = 0.5*(nabla_grad(u) + nabla_grad(u).T)
    mu = visc(u)
    Txx=2*visc(u)*epsilon[0,0]-pres;Tzz=2*visc(u)*epsilon[1,1]-pres;Txz=visc(u)*epsilon[0,1]
    Vdg = FunctionSpace(mesh, 'DG',1)
    sigma_xx = project(Txx+water_pressure,Vdg)
    sigma_zz = project(Tzz+water_pressure,Vdg)
    Txx = project(2*mu*epsilon[0,0],Vdg)
    Txz = project(2*mu*epsilon[0,1],Vdg)


    return pres,u,sigma_xx,sigma_zz,Txx,Txz

def solve_elastic(mesh,strain,surf,bot,length,mu,tol,head=-999999999, stress_bc=False,surf_crev_depth=0.0,bot_crev_depth=0.0,dKbu=0.0, water_bc=False):
    # Define density of ice, ocean water and gravity
    rho_i = 910.0  #kg/m^3
    rho_w = 1020.0 # kg/m^3
    g = 9.81 # m/s^2
    thick = surf-bot
    # Need to define displacement at left and right boundaries based on the stability number
    left_disp =  -0.5*strain*length
    right_disp =  0.5*strain*length

    txx = 2*mu*strain
    
    #S0=(rho_i*g*(1-rho_i/rho_w)*(surf-bot)/(2*txx+rho_i*g*strain*(surf-bot)/4*(1-rho_i/rho_w)))
    S0=rho_i*g*(1-rho_i/rho_w)*(surf-bot)/(2*txx)

    Kb = (S0-2)/S0
    #S0=(rho_i*g*(1-rho_i/rho_w)*ice_thick/(4*mu*strain))
    print('Stability number S0',S0,'buttressing number',Kb)



    # Define mixed-order Taylor hood function space
    degree = 2
    scalar_el = FiniteElement("CG", mesh.ufl_cell(), degree) 
    vector_el = VectorElement("CG", mesh.ufl_cell(), degree+1)
    V = VectorFunctionSpace(mesh, "CG", degree+1)     
    system_el = MixedElement([scalar_el, vector_el])
    system = FunctionSpace(mesh, system_el) 
    vector2 = VectorFunctionSpace(mesh, "CG", degree+1)
    scalar1 = FunctionSpace(mesh, "CG", degree)



    boundaries = MeshFunction("size_t", mesh, mesh.topology().dim() - 1)
    boundaries.set_all(0)




    water_pressure = Expression(("A*(sea_level - x[1])*(x[1]<sea_level)"), A=rho_w * g,
            sea_level=0,degree=degree)
    
    melt_density = 0.0
    

    # Define body force (gravity)
    #rho_g = 10.0 # Density times gravity
    f = Constant((0.0, -Constant(rho_i*g)))

    # Define strain and stress
    def epsilon(u):
        return 0.5*(nabla_grad(u) + nabla_grad(u).T)



    # Define trial and test functions
    (q,v) = TestFunctions(system)
    (p, u) = TrialFunctions(system)

    # We need a subdomain data object to mark the boundary
    boundaries = MeshFunction("size_t", mesh, mesh.topology().dim() - 1)
    boundaries.set_all(0)

    

    # Mark Bottom.  Need to do this first 
    class Bottom(SubDomain):
        def inside(self, x, on_boundary):
            "Defines boundaries of right subdomain."
            return on_boundary and x[1]<=0
    GAMMA_1 = Bottom()
    GAMMA_1.mark(boundaries, 1,check_midpoint=False)

    class Top(SubDomain):
        def inside(self, x, on_boundary):
            "Defines boundaries of right subdomain."
            return on_boundary and x[1]>0
    GAMMA_2 = Top()
    GAMMA_2.mark(boundaries, 2,check_midpoint=False)

    class Left(SubDomain):
        def inside(self, x, on_boundary):
            "Defines boundaries of left subdomain."
            return on_boundary and near(x[0], 0, tol)

    GAMMA_3 = Left()
    GAMMA_3.mark(boundaries, 3,check_midpoint=False)

    #GAMMA_3 = Left()
    #GAMMA_3.mark(boundaries, 4,check_midpoint=False)

    # Mark right velocity boundary condition
    class Right(SubDomain):
        def inside(self, x, on_boundary):
            "Defines boundaries of right subdomain."
            return on_boundary and on_boundary and near(x[0], length, tol)
        
    GAMMA_4 = Right()
    GAMMA_4.mark(boundaries, 4,check_midpoint=False)


    # If we want to constrain the bed to avoid flexure and uplift . . .
    class Bed(SubDomain):
        def inside(self, x, on_boundary):
            "Defines boundaries of right subdomain."
            return on_boundary and near(x[1], bot, tol)
    
    #GAMMA_5 = Bed()
    #GAMMA_5.mark(boundaries, 5,check_midpoint=False)




    if stress_bc==False:
        bc_left = DirichletBC(system.sub(1).sub(0), Constant(left_disp), boundaries, 3)
        bc_right = DirichletBC(system.sub(1).sub(0), Constant(right_disp), boundaries, 4)
    else:
        bc_left = DirichletBC(system.sub(1).sub(0), Constant(0.0), boundaries, 3)
        
    bc_bot = DirichletBC(system.sub(1).sub(1), Constant(0.0), boundaries, 5)
    
    
    #bcs = [bc_left,bc_right,bc_bot]
    if stress_bc==False:
        bcs = [bc_left,bc_right]
    else:
        bcs = [bc_left]
    #bcs.append(bc_bot)

    ds = Measure('ds', domain=mesh, subdomain_data=boundaries)

    # Define the variational problem 
    N = FacetNormal(mesh)
    normE = as_vector([N[0], N[1]])
    tanE = as_vector([-N[1], N[0]])

    z_vector = interpolate(Constant((0.0, 1.0)), vector2) # Vertical vector pointing upwards
    x_vector = interpolate(Constant((1.0, 0.0)), vector2) # Horizontal vector pointing out
    #below_sea_level=Expression("x[1]<sea_level",sea_level=0,degree=degree)
    water_pressure = Expression(("A*(sea_level - x[1])*(x[1]<sea_level)"), A=rho_w * g,
           sea_level=0,degree=degree) # Water pressure
    
    #water_pressure = Expression(("Maximum(A*(sea_level - x[1])*(x[1]<sea_level),B*(head-x[1])*(x[1]<head)"), A=rho_w * g,
    #       sea_level=0,B=melt_density*g,head = head,degree=degree) # Water pressure

    #melt_pressure = Expression("A*(head-x[1])*(x[1]<head)",A=melt_density*g,head = head,degree=degree)
    surf_new = surf#-0.0*strain*(surf-bot)*(1-rho_i/rho_w)

    # If I increase the hydrostatic pressure slightly, crevasse propagation stabilizes, including for 1.01
    #txx_expression = Expression("2.9859659599880564*txx*(surf-x[1])*(surf-x[1])/H/H",txx=txx,surf=surf,H=surf-bot,degree=degree)
    #txx_expression = Expression("H/surf/1.389*txx*(x[1]>0)",txx=txx,surf=surf,H=surf-bot,degree=degree)

    #ice_pressure = Expression("1.0*(A*(surf-x[1])-2*2*txx*(surf-x[1])/H)",A=rho_i*g,surf=surf,H=surf-bot,txx=txx,surf_crev_depth=surf_crev_depth,degree=degree)
    ice_pressure = Expression("(A*(surf-x[1])-2*txx)",A=rho_i*g,surf=surf,H=surf-bot,txx=txx,surf_crev_depth=surf_crev_depth,degree=degree)
    #ice_pressure1 = Expression("-2*txx*(surf-x[1])/(surf-surf_crev_depth)*(x[1]>surf_crev_depth)",A=rho_i*g,surf=surf,H=surf-bot,txx=txx,surf_crev_depth=surf_crev_depth,degree=degree)
    #ice_pressure2 = Expression("(A*(surf-x[1])-2*txx*(x[1]<surf_crev_depth)*(x[1]>bot_crev_depth))",A=rho_i*g,surf=surf,bot=bot,H=surf-bot,txx=txx,surf_crev_depth=surf_crev_depth,bot_crev_depth=bot_crev_depth,degree=degree)
    #ice_pressure3 = Expression("-2*txx*(x[1]-bot)/(bot_crev_depth-bot)*(x[1]<bot_crev_depth)",A=rho_i*g,surf=surf,bot=bot,H=surf-bot,txx=txx,bot_crev_depth=bot_crev_depth,degree=degree)
    
    #print(water_bc)
    if water_bc==True:
        ice_pressure = water_pressure

    #ice_pressure = water_pressure
    #ice_pressure = ice_pressure2 + ice_pressure1+ice_pressure3
    #txx = rho_i*g*thick*(1-rho_i/rho_w)/4

    eta = 0
    #txx_new = -g*(eta**2*rho_w**2 - thick*rho_i*(thick - 2*eta)*rho_w + thick**2*rho_i**2)/(4*thick*rho_w)
    #eta1 = -(thick*g*rho_i - np.sqrt(thick**2*g**2*rho_i*rho_w + 4*thick*g*txx*rho_w))/(g*rho_w)
    #eta2 = -(thick*g*rho_i + np.sqrt(thick**2*g**2*rho_i*rho_w + 4*thick*g*txx*rho_w))/(g*rho_w)
    #print('S0 with buttressing',rho_i*g*(1-rho_i/rho_w)*(surf-bot)/(2*txx_new))

    calving_front_pressure = Expression(("A*(sea_level - x[1])*(x[1]<sea_level)"), A=rho_w * g,
           sea_level=eta,degree=degree) # Water pressure
    #ice_pressure=calving_front_pressure
    lateral_shear = Constant(0.0)

    L = inner(2*mu*epsilon(u), epsilon(v))*dx \
                - inner(nabla_div(v), p)*dx \
                + inner(nabla_div(u), q)*dx \
                - inner(f, v)*dx \
                + inner(water_pressure*normE, v)*ds(1) \
                - inner(Constant(1.0)*(rho_w-rho_i)*g*N[1]*dot(u,z_vector)*z_vector, v)*ds(1) \
                + inner(Constant(1.0)*(rho_i)*g*N[1]*dot(u,z_vector)*z_vector, v)*ds(2)\
                + inner(ice_pressure*normE, v)*ds(4) \
                - inner(Constant(0.0)*(rho_w)*g*N[1]*dot(u,z_vector)*z_vector, v)*ds(1) \
                #+ inner(lateral_shear*u,v)*dx \
                #- inner(Constant(dKbu*mu)*(Constant(strain*length)-dot(u,normE)),dot(v,normE))*ds(4)

    
                

    

    # Solve the problem
    w = Function(system)
    problem = LinearVariationalProblem(lhs(L), rhs(L), w, bcs)  
    solver = LinearVariationalSolver(problem)
    solver.solve()
    pres, u = w.split(deepcopy=True)

    #if stress_bc == False:
    #    GAMMA_5 = Bed()
    #    GAMMA_5.mark(boundaries, 5,check_midpoint=False)
    
    
    strain_energy_density = (inner(2*mu*epsilon(u), epsilon(u))- pres * nabla_div(u))*dx 
    W_constant_water = assemble(inner(water_pressure * normE, u) * ds(1))
    #E_winkler = assemble(0.5 * (rho_w) * g * N * dot(u, z_vector) * dot(u, z_vector) * ds(1))
    u_vertical = dot(u, z_vector)
    E_winkler = assemble(0.5 * (rho_w) * g * N[1] * (u_vertical**2) * ds(1))
    E_elastic = assemble(0.5 * (inner(2*mu*epsilon(u), epsilon(u)) - pres * nabla_div(u)) * dx)
    Pi_total = E_elastic - W_constant_water + E_winkler


    #strain_energy_density = (inner(2*mu*epsilon(u), epsilon(u)))*dx 



    # Traction along side boundary    
    #if stress_bc == True:    
    #    traction_side = assemble(inner(ice_pressure*normE, u)*ds(4))
    #else:
    #    traction_side = 0.0

    traction_side = assemble(inner(ice_pressure*normE, u)*ds(4))
    
    # Option #1 Include bottom restoring forces?
    #traction_b = assemble(inner((rho_w)*g*N[1]*dot(u,z_vector)*z_vector, u)*ds(1) +inner(water_pressure*normE, u)*ds(1))
    
    # Option #2 Include all restoring forces along top and bottom???
    traction_b = assemble(- inner((rho_w-rho_i)*g*N[1]*dot(u,z_vector)*z_vector, u)*ds(1)+ inner((rho_i)*g*N[1]*dot(u,z_vector)*z_vector, u)*ds(2) +inner(water_pressure*normE, u)*ds(1))
    
    


    # Option #3 Just include water pressure as an energy source?
    #traction_b = assemble(inner(water_pressure*normE, u)*ds(1))

    total_strain_energy = assemble(strain_energy_density)

    total_strain_energy=Pi_total

    if stress_bc==True:
        #traction_b = E_winkler_spring + W_water_constant
        W_ice_side = assemble(inner(ice_pressure * normE, u) * ds(4))
        total_strain_energy = E_elastic + W_ice_side + W_constant_water + E_winkler
        #total_strain_energy+= -traction_side
        #total_strain_energy = E_internal_unscaled + W_ice_side + traction_b
    else:
        #total_strain_energy = E_internal_unscaled - (2.0 * W_water_constant) + E_winkler_spring
        total_strain_energy = E_elastic - W_constant_water + E_winkler

    # total_strain_energy = E_elastic
    #print("Average Strain Energy:", total_strain_energy/(surf-bot)/length,'Traction Side',traction_side/(surf-bot)/length,'Traction Buoyancy',traction_b/(surf-bot)/length)
    # We assume crevasses are far from the boundary and thus do not include the work from traction on the right wall
    
    # Added side traction subtraction back into the state of play????
    #if stress_bc == True:
    #    total_strain_energy = total_strain_energy  + traction_side + traction_b
    #else:
    #    total_strain_energy = total_strain_energy - traction_b


    #if stress_bc==True:
    #    
    #else:
    #    total_strain_energy = total_strain_energy  + traction_b + traction_side

    # Integrate over the entire domain
    
    #strain_energy_density = inner(2*mu*epsilon(u), epsilon(u))*dx
    #traction_energy_density = inner(2*mu*epsilon(u), epsilon(u))*ds
    #traction_energy_density = - assemble(inner((rho_w-rho_i)*g*N[1]*dot(u,z_vector)*z_vector, u)*ds(1))
    #traction_energy_density +=  assemble(inner(water_pressure*normE, u)*ds(1)) 
    #traction_energy_density +=  inner((rho_i)*g*N[1]*dot(u,z_vector)*z_vector, u)*ds(2)
    #traction_energy_density +=  inner(ice_pressure*normE, u)*ds(4)
    #total_strain_energy = assemble(strain_energy_density)

    n = FacetNormal(mesh)
    Vdg = FunctionSpace(mesh, 'DG',degree-1)
    epsilon = 0.5*(nabla_grad(u) + nabla_grad(u).T) # pyright: ignore[reportUndefinedVariable]
    Txx=2*mu*epsilon[0,0]-pres
    Tzz=2*mu*epsilon[1,1]-pres
    Txz=mu*(epsilon[0,1]+epsilon[1,0])
    Unity = project(Constant(1.0),Vdg)
    #print('average strain along left and right boundaries',assemble(grad(u)[0,0]*ds(4)))
    #print('Horizontal Force Balance',assemble(grad(Txx)[0]*dx)/assemble(Unity*dx)+assemble(grad(Txz)[1]*dx)/assemble(Unity*dx),'integrated over domain')
    #print('Vertical Force Balance',assemble((grad(Tzz)[1]-rho_i*g)*dx+grad(Txz)[0]*dx)/assemble(Unity*dx),'integrated over domain')
    #print('Txx',assemble(Txx*dx)/assemble(Unity*dx)/1e3,'kPa, Txz',assemble(Txz*dx)/assemble(Unity*dx)/1e3,'kPa','Tzz',assemble(Tzz*dx)/assemble(Unity*dx)/1e3)
    #print('tau_xx',assemble(2*mu*epsilon[0,0]*dx)/assemble(Unity*dx)/1e3,'kPa','txx',txx/1e3,'tau_xz',assemble(mu*(epsilon[0,1]+epsilon[1,0])*dx)/assemble(Unity*dx)/1e3,'kPa')
    #print('Stress difference',assemble((Txx-Tzz)*dx)/assemble(Unity*dx)/1e3,'integrated over domain')

    #print('Horizontal force balance along top surface',assemble((Txx*n[0]+Txz*n[1])*ds(2)))
    #print('Horizontal force balance along bottom surface',assemble((Txx*n[0]+Txz*n[1])*ds(1)))
    #print('Horizontal force balance along left edge',assemble((Txx*n[0]+Txz*n[1])*ds(3))/assemble(Unity*ds(3)))
    #print('Horizontal force balance along right edge',assemble((Txx*n[0]+Txz*n[1])*ds(4))/assemble(Unity*ds(4)))
    #print('Horizontal force balance along top edge',assemble((Txx*n[0]+Txz*n[1])*ds(2))/assemble(Unity*ds(2)))
    #print('Horizontal force balance along bottom edge',assemble((Txx*n[0]+Txz*n[1])*ds(2))/assemble(Unity*ds(1)))
    #print('Depth averaged deviator stress left edge',assemble((2*mu*epsilon[0,0])*ds(3))/assemble(Unity*ds(3)))
    #print('Depth averaged deviator stress right edge',assemble((2*mu*epsilon[0,0])*ds(4))/assemble(Unity*ds(4)))
    #print('Total horizontal force balance',(assemble((Txx*n[0]+Txz*n[1])*ds(2))+assemble((Txx*n[0]+Txz*n[1])*ds(1))+assemble((Txx*n[0]+Txz*n[1])*ds(3))+assemble((Txx*n[0]+Txz*n[1])*ds(4))))

    #print('Vertical force balance along top surface',assemble((Txz*n[0]+Tzz*n[1])*ds(2)))
    #print('Vertical force balance along bottom surface',assemble((Txz*n[0]+Tzz*n[1])*ds(1)))
    #print('Vertical force balance along left edge',assemble((Txz*n[0]+Tzz*n[1])*ds(3)))
    #print('Vertical force balance along right edge',assemble((Txz*n[0]+Tzz*n[1])*ds(4)))
    #print('Total vertical force balance',assemble((Txz*n[0]+Tzz*n[1])*ds(2))+assemble((Txz*n[0]+Tzz*n[1])*ds(1))+assemble((Txz*n[0]+Tzz*n[1])*ds(3))+assemble((Txz*n[0]+Tzz*n[1])*ds(4)))
    sigma_xx = project(Txx+water_pressure,Vdg)
    sigma_zz = project(Tzz+water_pressure,Vdg)
    Txx = project(2*mu*epsilon[0,0]-pres,Vdg)
    Txz = project(mu*(epsilon[0,1]+epsilon[1,0]),Vdg)
    pres = project(pres,Vdg)

    Unity = project(Constant(1.0),Vdg)

    strain_ave = assemble(epsilon[0,0]*dx)/assemble(Unity*dx)
    Txx_ave = assemble(2*mu*epsilon[0,0]*dx)/assemble(Unity*dx)

    #print("Average strain",strain_ave/strain,"Txx_ave",Txx_ave/txx,"Average Strain Energy:", total_strain_energy/(surf-bot)/length,'Traction Side',traction_side/(surf-bot)/length,'Traction Buoyancy',traction_b/(surf-bot)/length)
    txx = 2*mu*strain_ave
    S0=rho_i*g*(1-rho_i/rho_w)*(surf-bot)/(2*txx)
    
   
    wmean = assemble(u[1]*dx)/assemble(Unity*dx)
    print('Effective Stability number S0',S0,'Energy',total_strain_energy/(surf-bot)/length,'Mean uplift',wmean,"Average strain",strain_ave/strain,"Txx_ave",Txx_ave/(2*mu*strain),)
    displace = (assemble(u[0]*ds(4))/assemble(Unity*ds(4))-assemble(u[0]*ds(3))/assemble(Unity*ds(3)))
    print('Net displacement',(assemble(u[0]*ds(4))/assemble(Unity*ds(4))-assemble(u[0]*ds(3))/assemble(Unity*ds(3))))
    #zed = Expression("x[1]",degree=degree)
    #print('Bending moment',assemble(zed*ice_pressure*ds(4))/(surf-bot)/1e9)
    Kb_eff = Kb*(1-(displace-strain*length)/(strain*length))
    #print('Effective buttressing number',Kb_eff,'Effective S0',2/(1-Kb_eff))
    
    


    # Integrate over the entire domain
    #print("Average Strain Energy:", total_strain_energy/(surf-bot)/length)


    return pres,u,sigma_xx,sigma_zz,Txz,total_strain_energy/(surf-bot)/length



def get_crack_face_data(u_solution, tip_x, tip_y, mesh,bot_crev=True,tol=1e-8):
    distances = []
    displacements_x = []
    xcrack = []
    for vertex in vertices(mesh):
        x, y = vertex.point().x(), vertex.point().y()
        #print(np.abs(x-tip_x),y)
        if bot_crev==True:
            if (np.abs(tip_x-x)<=tol) and y < tip_y:
                r = np.sqrt((x-tip_x)**2+(y-tip_y)**2)
                if r > 1e-9: # Exclude tip node
                    disp_val = u_solution(x, y)
                    distances.append(r)
                    displacements_x.append(disp_val[0]) # Extract v
                    xcrack.append(x)
        if bot_crev==False:
            if (np.abs(tip_x-x)<=tol) and y > tip_y:
                r = np.sqrt((x-tip_x)**2+(y-tip_y)**2)
                if r > 1e-9: # Exclude tip node
                    disp_val = u_solution(x, y)
                    distances.append(r)
                    displacements_x.append(disp_val[0]) # Extract v
                    xcrack.append(x)
    sorted_indices = np.argsort(distances)
    return np.array(distances)[sorted_indices], np.array(displacements_x)[sorted_indices],np.array(xcrack)[sorted_indices]


def get_KI(mu,tip_x,tip_y,u,mesh,bot_crev=True,tol=1e-8):
    
    distances, displacements_x,xcrack = get_crack_face_data(u, tip_x, tip_y, mesh,bot_crev,tol=tol)
    rl=distances[1:-2:2];ul=displacements_x[1:-2:2];xl=xcrack[1:-2:2]
    rr=distances[0:-2:2];ur=displacements_x[0:-2:2];xr=xcrack[0:-2:2]


    du = (ur-ul)*np.sign(xr-xl)
    #side = np.sign(xcrack-tip_x)
    #r = distances
    KI = np.sqrt(2*np.pi/rl)*mu/2*du

    coefficients = np.polyfit(rl[0:3], KI[0:3], 1)
    polynomial = np.poly1d(coefficients)
    KI = polynomial(0.0)
    return KI

def J_integral(mu,tip_x,tip_y,u,mesh,bot_crev=True,tol=1e-8,R=10.0):
    def epsilon(u): return sym(grad(u))
    def sigma(u): return 2*mu*epsilon(u)
    def W(u): return 0.5*inner(sigma(u), epsilon(u))

    # Should this be DG or CG?
    V_q = FunctionSpace(mesh, "CG", 1)
    q = Function(V_q)
    
    # Expression: 1 at tip, linear decay to 0 at radius R
    #tip_coords = Expression(("x[0]-x0", "x[1]-y0"), x0=tip_x, y0=tip_y, degree=1)
    
    #r = sqrt(tip_coords[0]**2 + tip_coords[1]**2)

    #r = project(Expression("sqrt(pow((x[0]-tip_x),2)+pow((x[1]-tip_y),2))",tip_x = tip_x,tip_y = tip_x,degree=1),V_q)
    r = project(Expression("sqrt(pow((x[1]-tip_y),2)+pow((x[0]-tip_x),2))",tip_x = tip_x,tip_y = tip_y,degree=1),V_q)

    
    q = project(Expression("r < R ? (R-r)/R : 0", r=r,R=R, degree=1), V_q)

    # Try to compute J-Integral components
    # For a crack oriented along the x-axis (crack direction = (0, 1))???
    u_grad_y = grad(u)[:, 0] # du_i / dx_1
    # J-integral integrand: (sigma_ij * du_i/dx_1 - W * delta_1j) * dq/dx_j
    j_integrand = (inner(sigma(u), grad(u_grad_y)) - W(u) * grad(q)[1]) * dx
    

    J_value = assemble(j_integrand)
   
    KI = sqrt(J_value * float(mu))
    #print(f"Mode I SIF: {KI}")
    return  np.real(KI)


