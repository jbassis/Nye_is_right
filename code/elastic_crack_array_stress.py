"""
Solve for zero-stress and stress intensity factor for sharp elastic cracks
"""

from importlib import reload
import sys
import numpy as np
from scipy.interpolate import interp1d



import make_mesh
reload(make_mesh)
from make_mesh import *

import crack_solve
reload(crack_solve)

import pylab as plt
plt.ion()

# Adjustable parameters
S0 = 2.0# stability parameter
# Define density of ice, ocean water and gravity
rho_i = 910.0  #kg/m^3
rho_w = 1020.0 # kg/m^3
g = 9.81 # m/s^2
slope = 0.0

dKbu = 0.0



ice_thick = 400.0 # ice thickness (meters)
crevasse_spacing = ice_thick/8# spacing between crevasses
length = ice_thick*12

# Define mesh 
bot = -rho_i/rho_w*ice_thick # bottom of ice shelf
surf = (1-rho_i/rho_w)*ice_thick # top of ice shelf


head=bot # Hydrolic head (set to large negative number for no water in surface crevasses)



# Define material properties
E = 1.0E9   # Young's modulus
nu = 0.5 # Poisson's ratio
mu = E / (2.0*(1.0 + nu))
#lmbda = E*nu / ((1.0 + nu)*(1.0 - 2.0*nu))

# Need to define displacement at left and right boundaries based on the stability number
strain=(rho_i*g*(1-rho_i/rho_w)*ice_thick/(4*mu*S0))


bot_crev_depth = bot+ice_thick*rho_i/rho_w/S0
surf_crev_depth = surf-ice_thick*(1-rho_i/rho_w)/S0

# Default parameters
bot_crev_depth_ref = bot+ice_thick*rho_i/rho_w/S0*1.012
surf_crev_depth_ref = surf-ice_thick*(1-rho_i/rho_w)/S0*1.0955
if crevasse_spacing<=ice_thick/16:
    dz = ice_thick/600
    bot_crev_depth = bot+ice_thick*rho_i/rho_w/S0*1.012
    surf_crev_depth = surf-ice_thick*(1-rho_i/rho_w)/S0*1.0955

    bot_crev_depth = bot+ice_thick*rho_i/rho_w/S0*1.04
    surf_crev_depth = surf-ice_thick*(1-rho_i/rho_w)/S0*1.109

    bot_crev_depth = bot+1/S0*rho_i/rho_w*ice_thick
    surf_crev_depth = surf-1/S0*(1-rho_i/rho_w)*ice_thick

elif crevasse_spacing==ice_thick/8:
    dz = ice_thick/150
    bot_crev_depth = bot+ice_thick*rho_i/rho_w/S0*1.025
    surf_crev_depth = surf-ice_thick*(1-rho_i/rho_w)/S0*1.19
    surf_crev_depth = surf-ice_thick*(1-rho_i/rho_w)/S0*1.205
elif crevasse_spacing==ice_thick/4:
    dz = ice_thick/8
    bot_crev_depth = bot+ice_thick*rho_i/rho_w/S0*1.048
    surf_crev_depth = surf-ice_thick*(1-rho_i/rho_w)/S0*1.343
    bot_crev_depth = bot+ice_thick*rho_i/rho_w/S0*1.049
    surf_crev_depth = surf-ice_thick*(1-rho_i/rho_w)/S0*1.379
elif crevasse_spacing==ice_thick/2:
    dz = ice_thick/5
    bot_crev_depth = bot+ice_thick*rho_i/rho_w/S0*1.096
    surf_crev_depth = surf-ice_thick*(1-rho_i/rho_w)/S0*1.49

    bot_crev_depth = bot+ice_thick*rho_i/rho_w/S0*1.0975
    surf_crev_depth = surf-ice_thick*(1-rho_i/rho_w)/S0*1.527
elif crevasse_spacing==ice_thick:
    dz = ice_thick/70
    bot_crev_depth = bot+ice_thick*rho_i/rho_w/S0*1.2023
    surf_crev_depth = surf-ice_thick*(1-rho_i/rho_w)/S0*1.525
    # Deeper penetration to keep KI to less than 1 kPa
    bot_crev_depth = bot+ice_thick*rho_i/rho_w/S0*1.203
    surf_crev_depth = surf-ice_thick*(1-rho_i/rho_w)/S0*1.62
elif crevasse_spacing==ice_thick*2:
    dz = ice_thick/50
    #bot_crev_depth = bot+ice_thick*rho_i/rho_w/S0*1.388
    #surf_crev_depth = surf-ice_thick*(1-rho_i/rho_w)/S0*1.17

    bot_crev_depth = bot+ice_thick*rho_i/rho_w/S0*1.38925
    surf_crev_depth = surf-ice_thick*(1-rho_i/rho_w)/S0*1.206
elif crevasse_spacing==ice_thick*4:
    dz = ice_thick/150
    bot_crev_depth = bot+ice_thick*rho_i/rho_w/S0*1.579
    surf_crev_depth = surf-ice_thick*(1-rho_i/rho_w)/S0*0.45
elif crevasse_spacing==ice_thick*8:
    dz = ice_thick/150
    bot_crev_depth = bot+ice_thick*rho_i/rho_w/S0*1.7546
    surf_crev_depth = surf-ice_thick*(1-rho_i/rho_w)/S0*0.00000000001
elif crevasse_spacing==ice_thick*16:
    bot_crev_depth = bot+ice_thick*rho_i/rho_w/S0*1.88
    surf_crev_depth = surf-ice_thick*(1-rho_i/rho_w)/S0*0.00000000001
elif crevasse_spacing==ice_thick*32:
    #dz = ice_thick/50
    bot_crev_depth = bot+ice_thick*rho_i/rho_w/S0*1.9695
    surf_crev_depth = surf-ice_thick*(1-rho_i/rho_w)/S0*0.00000000001
elif crevasse_spacing==ice_thick*64:
    dz = ice_thick/50
    bot_crev_depth = bot+ice_thick*rho_i/rho_w/S0*2.0465
    surf_crev_depth = surf-ice_thick*(1-rho_i/rho_w)/S0*0.00000000001
elif crevasse_spacing==ice_thick*128:
    dz = ice_thick/50
    bot_crev_depth = bot+ice_thick*rho_i/rho_w/S0*2.141
    surf_crev_depth = surf-ice_thick*(1-rho_i/rho_w)/S0*0.00000000001
    bot_crev_depth = bot+ice_thick*rho_i/rho_w/S0*2.141

bot_crev_depth_ref = bot_crev_depth-bot 
surf_crev_depth_ref = surf-surf_crev_depth


#bot_crev_depth_ref = ice_thick*rho_i/rho_w/S0*1.012
#surf_crev_depth_ref = ice_thick*(1-rho_i/rho_w)/S0*1.0955
bot_crev =  bot  + np.array([bot_crev_depth_ref*0.5,bot_crev_depth_ref,bot_crev_depth_ref*1.1,bot_crev_depth_ref*1.15])
surf_crev = surf - np.array([surf_crev_depth_ref*0.1,surf_crev_depth_ref,surf_crev_depth_ref*1.25,surf_crev_depth_ref*1.5]) 


n = 40
#bot_crev_depth_ref = 217.0
#surf_crev_depth_ref = 32.15

bot_crev =  bot  + np.array([bot_crev_depth_ref*0.5,bot_crev_depth_ref,bot_crev_depth_ref*1.1,bot_crev_depth_ref*1.15])
surf_crev = surf - np.array([surf_crev_depth_ref*0.1,surf_crev_depth_ref,surf_crev_depth_ref*1.25,surf_crev_depth_ref*1.5]) 


frac = np.linspace(0.1,1.0,n)
#frac = np.linspace(0.1,1,n)
#surf_crev_depth_ref = 10.9
#bot_crev_depth_ref =  216.7


bot_crev =  bot  + frac*bot_crev_depth_ref
surf_crev = surf - frac*surf_crev_depth_ref*0
bot_crev =  bot  + frac*ice_thick


tol = 1e-7
eps = 1e-8
stress_bot = []
stress_surf = []
KI_bot = []
KI_surf = []
KI_bot_J = []
rs = []
rb = []
dz = ice_thick/10.0*2
N = 0
crev_pos = crevasse_spacing/2+N*crevasse_spacing
#crev_pos = length/2
#crev_pos = 0.0
crev_pos = crevasse_spacing/2
#crev_pos = length/2+crevasse_spacing/2
stress_bc_flag = False
water_bc = False
E = []
for bot_crev_depth,surf_crev_depth in zip(bot_crev,surf_crev):
    #if bot_crev_depth > -126.78018576:
    #    break
    surf_crev_depth = surf
    if bot_crev_depth>=surf_crev_depth:
        break
    bot_crev_depth = np.maximum(bot_crev_depth,bot)
    #print(bot_crev_depth,surf_crev_depth)
    #mesh1=make_mesh.periodic_cracked_mesh(bot,surf,length,dz,bot_crev_depth=bot_crev_depth,surf_crev_depth=surf_crev_depth,tol=tol*10)
    
    #  Apply stress bc at location of crack
    #mesh1=make_mesh.many_cracks(bot,surf,length,dz,bot_crev_depth=bot_crev_depth,surf_crev_depth=surf_crev_depth,tol=2*tol,crack_spacing=crevasse_spacing)
    # Appply stress bc away from location of crack
    if crev_pos == crevasse_spacing/2:#crevasse_spacing/2:
        mesh1=make_mesh.make_mesh_with_cracks(bot,surf,length,dz,bot_crev_depth=bot_crev_depth,surf_crev_depth=surf_crev_depth,tol=2*tol,crack_spacing=crevasse_spacing)
        #mesh1=make_mesh.make_rect_cracks(bot,surf,length,dz,bot_crev_depth=bot_crev_depth,surf_crev_depth=surf_crev_depth,tol=tol,crack_spacing=crevasse_spacing)
    else:
        mesh1=make_mesh.many_cracks(bot,surf,length,dz,bot_crev_depth=bot_crev_depth,surf_crev_depth=surf_crev_depth,tol=2*tol,crack_spacing=crevasse_spacing)
        #mesh1=make_mesh.many_cracks_surface(bot,surf,length,dz,bot_crev_depth=bot_crev_depth,surf_crev_depth=surf_crev_depth,tol=2*tol,crack_spacing=crevasse_spacing)
    # Rectangular cracks
    #mesh1=make_mesh.make_rect_cracks(bot,surf,length,dz,bot_crev_depth=bot_crev_depth,surf_crev_depth=surf_crev_depth,tol=tol,crack_spacing=crevasse_spacing)
    
    # Triangular cracks
    #mesh1=make_mesh.make_mesh_with_cracks(bot,surf,length,dz,bot_crev_depth=bot_crev_depth,surf_crev_depth=surf_crev_depth,tol=2*tol,crack_spacing=crevasse_spacing)
    #mesh1=make_mesh.many_cracks(bot,surf,length,dz,bot_crev_depth=bot_crev_depth,surf_crev_depth=surf_crev_depth,tol=tol,crack_spacing=crevasse_spacing)
    # Single crack in the middle of the mesh
    #mesh1=make_mesh.cracked_mesh(bot,surf,length,dz,bot_crev_depth=bot_crev_depth,surf_crev_depth=surf_crev_depth,tol=tol)
    #mesh1=make_mesh.make_variable_ice_thick_with_cracks(bot,surf,length,dz,bot_crev_depth=bot_crev_depth,surf_crev_depth=surf_crev_depth,tol=tol,crack_spacing=crevasse_spacing,slope=slope)

    pres,u,sigma_xx,sigma_zz,Txz,energy = crack_solve.solve_elastic(mesh1,strain,surf,bot,length,mu,tol=eps,head=head,stress_bc=stress_bc_flag,surf_crev_depth=0.0*(surf-surf_crev_depth),dKbu=dKbu,water_bc=water_bc)
    
    #ux,uz=u.split()
    #u_left = ux(crev_pos-tol-eps,bot_crev_depth)
    #u_right = ux(crev_pos+tol+eps,bot_crev_depth)
    #print('Crack tip opening dislacement',u_right-u_left)
    E.append(energy)
    #KI_bot.append(crack_solve.get_KI(mu,crev_pos,bot_crev_depth,u,mesh1,bot_crev=True,tol=tol))
    #print('Bottom crevasse stress intensity factor',KI_bot[-1]/1e3,'kPa')

    #KI_J=crack_solve.J_integral(mu,crev_pos,bot_crev_depth,u,mesh1,bot_crev=True,tol=1e-8,R=10.0)
    #KI_bot_J.append(KI_J)
    #print('Bottom crevasse stress intensity factor from J-integral',KI_J/1e3,'kPa')

    #if surf_crev_depth_ref>ice_thick/100:
    #KI_surf.append(crack_solve.get_KI(mu,crev_pos,surf_crev_depth,u,mesh1,bot_crev=False,tol=tol))
    #print('Surface crevasse stress intensity factor',KI_surf[-1]/1e3,'kPa')
    #else:#
    #    KI_surf.append(0.0)
    #stress_bot.append(sigma_xx(crev_pos,bot_crev_depth+eps))
    #stress_surf.append(sigma_xx(crev_pos,surf_crev_depth-eps))

    stress_bot.append(sigma_xx(crev_pos,bot_crev_depth))
    stress_surf.append(sigma_xx(crev_pos,surf_crev_depth))
   
    
    #print('Stress at bottom crevasse tip',sigma_xx(crev_pos-2*tol,bot_crev_depth)/1e3,'kPa','Stress at surface crevasse tip',sigma_xx(crev_pos-2*tol,surf_crev_depth)/1e3,'kPa','sigma_zz',sigma_zz(crev_pos-2*tol,surf_crev_depth)/1e3,'kPa','theoretical',-rho_i*g*surf_crev_depth/1e3)
    #print('Stress at bottom crevasse tip',sigma_xx(crev_pos-tol,bot_crev_depth)/1e3,'kPa','Stress at surface crevasse tip',sigma_xx(crev_pos-tol,surf_crev_depth)/1e3,'kPa','sigma_zz',sigma_zz(crev_pos-2*tol,surf_crev_depth)/1e3,'kPa','theoretical',-rho_i*g*surf_crev_depth/1e3)
    #print('Stress at bottom crevasse tip',sigma_xx(crev_pos,bot_crev_depth+eps/100)/1e3,'kPa','Stress at surface crevasse tip',sigma_xx(crev_pos,surf_crev_depth-eps/100)/1e3,'kPa','sigma_zz',sigma_zz(crev_pos,surf_crev_depth-eps/100)/1e3,'kPa')
    #print('Stress at bottom crevasse tip',sigma_xx(crev_pos,bot_crev_depth+eps)/1e3,'kPa','Stress at surface crevasse tip',sigma_xx(crev_pos,surf_crev_depth-eps)/1e3,'kPa','sigma_zz',sigma_zz(crev_pos,surf_crev_depth-eps)/1e3,'kPa')
    print('sigma_xx surf crev',sigma_xx(crev_pos,surf_crev_depth)/1e3,'kPa','sigma_zz surf crev',sigma_zz(crev_pos,surf_crev_depth)/1e3)
    print('sigma_xx bot crev',sigma_xx(crev_pos,bot_crev_depth+slope*rho_i/rho_w*crev_pos)/1e3,'kPa','sigma_zz bot crev',sigma_zz(crev_pos,bot_crev_depth+slope*rho_i/rho_w*crev_pos)/1e3)

    #print('KI at bottom crevasse tip',KI_bot[-1]/1e3,'kPa m^1/2','KI at surface crevasse tip',KI_surf[-1]/1e3,'kPa m^1/2')
    print('Crevasse penetration ratio', 1-(surf_crev_depth-bot_crev_depth)/ice_thick,'Surface crevasse ratio',(surf-surf_crev_depth)/ice_thick,'Bottom crevasse ratio', (-bot+bot_crev_depth)/ice_thick)
    
    rs.append((surf-surf_crev_depth)/ice_thick)
    rb.append((bot_crev_depth-bot)/ice_thick)

    if stress_bot[-1]<0:
        break
    
    #if stress_bot[-1]<10e3:
    #    break
#sx=[]
#sz=[]
#x=np.linspace(0,length,1001)
#for xx in x:
#    s1 = sigma_xx(xx,surf_crev_depth-eps)
#    s2 = sigma_zz(xx,surf_crev_depth-eps)
#    #print(xx/1e3,s1/1e3,s2/1e3)
#    sx.append(sigma_xx(xx,surf_crev_depth-eps))
#    sz.append(sigma_zz(xx,surf_crev_depth-eps))
#sx=np.array(sx)
#sz=np.array(sz)
#crack_pos=np.arange(0,length+crevasse_spacing,crevasse_spacing)+crevasse_spacing/2

#plt.clf();plt.plot(x,np.array(sx)/1e3);
#plt.plot(x,np.array(sz)/1e3,'r')
#plt.plot(x,(sx-sz)/1e3,'g')
#plt.plot(crev_pos,crev_pos*0,'ok')

plt.clf()
c=plot(sigma_xx,levels =np.linspace(-0.2e6,0.2e6,101) ,cmap="RdBu_r",extend='both');
#c=plot(sigma_xx,cmap="RdBu_r");
fig=plt.gcf()
plt.xlabel('m');plt.ylabel('m')
cbar = fig.colorbar(c, ticks=[-0.2e6, 0, 0.2e6],extend='both')
cbar.ax.set_yticklabels(['-200 kPa', '0 kPa', '200 kPa']) 
plt.plot([crev_pos,crev_pos],[bot+crev_pos*slope,bot_crev_depth],'k')
plt.plot([crev_pos,crev_pos],[surf,surf_crev_depth],'k')
#plt.plot([crev_pos,crev_pos],[bot,bot_crev_depth],'k')
#plt.plot(crev_pos-tol,surf_crev_depth-1e-8,'ok')
#plt.plot(crev_pos+tol,surf_crev_depth-1e-8,'ok')




polynomial = interp1d(stress_bot, rb,kind='linear',fill_value="extrapolate")
stress_bot_zero = polynomial(0.0)
print('')
#print("Best fitting bottom penetration depth based on stress",stress_bot_zero ,'+-',dz/ice_thick)

polynomial = interp1d(stress_surf, rs,kind='linear',fill_value="extrapolate")
stress_surf_zero = polynomial(0.0)
#print("Best fitting bottom penetration depth based on stress",stress_bot_zero ,'+-',dz/ice_thick)
print("Best combined depth based on stress",(stress_bot_zero+stress_surf_zero)*ice_thick/(ice_thick-slope*crev_pos))




#KI_J_r=rb[np.argmin(KI_bot_J)]
#KI_min = KI_bot_J[np.argmin(KI_bot_J)]
#print("Best fitting bottom penetration depth based on J-integral",KI_J_r ,'KI min',KI_min/1e3)


#polynomial = interp1d(KI_bot, rb,kind='linear',fill_value='extrapolate')
#try:
#    rb_KI = polynomial(0.0)
#    print("Best fitting bottom penetration depth based on KI",rb_KI,'+-',dz/ice_thick)
#except:
#    print("Stress intensity doesn't switch signs")
#polynomial = interp1d(KI_surf, rs,kind='linear')
#try:
#    rs_KI = polynomial(0.0)
#except:
#    print("Stress intensity doesn't switch signs")
#try:
#    
#except:
#    pass

#"""
E=np.array(E)
rb = np.array(rb)
#rs = np.array(rs)
#rt = np.array(rb)+np.array(rs)
#ps = interp1d(rs,E,kind='quadratic',fill_value="extrapolate")
pb = interp1d(rb,E,kind='quadratic',fill_value="extrapolate")

#rmax = np.max(rt)
#rmin = np.min(rt)
#rrs = np.linspace(np.min(rs),np.max(rs),101)
#id_best = np.argmin(ps(rrs))
#rs_best = rrs[id_best]
#Es_best = polynomial(rs_best)

rrb = np.linspace(np.min(rb),np.max(rb),101)
id_best = np.argmin(pb(rrb))
rb_best = rrb[id_best]
Eb_best = pb(rb_best)
print("Best fitting crevasse penetration depth based on Energy",rb_best)
#"""

"""
bot_crev_depth =  bot + stress_bot_zero*ice_thick
eps = 1e-8
if surf_crev_depth_ref>ice_thick/100:
    surf_crev_depth = surf - stress_surf_zero*ice_thick 
#    #surf_crev_depth = surf - KI_surf_zero*ice_thick 
else:
    surf_crev_depth = surf-0.000001
#mesh1=make_mesh.periodic_cracked_mesh(bot,surf,length,dz,bot_crev_depth=bot_crev_depth,surf_crev_depth=surf_crev_depth,tol=tol*10)

#mesh1=make_mesh.many_cracks(bot,surf,length,dz,bot_crev_depth=bot_crev_depth,surf_crev_depth=surf_crev_depth,tol=2*tol,crack_spacing=crevasse_spacing)
#mesh1=make_mesh.make_mesh_with_cracks(bot,surf,length,dz,bot_crev_depth=bot_crev_depth,surf_crev_depth=surf_crev_depth,tol=2*tol,crack_spacing=crevasse_spacing)
if crev_pos == length/2+crevasse_spacing/2:#crevasse_spacing/2:
    mesh1=make_mesh.make_mesh_with_cracks(bot,surf,length,dz,bot_crev_depth=bot_crev_depth,surf_crev_depth=surf_crev_depth,tol=2*tol,crack_spacing=crevasse_spacing)
    mesh1=make_mesh.make_rect_cracks(bot,surf,length,dz,bot_crev_depth=bot_crev_depth,surf_crev_depth=surf_crev_depth,tol=tol,crack_spacing=crevasse_spacing)
else:
    mesh1=make_mesh.many_cracks(bot,surf,length,dz,bot_crev_depth=bot_crev_depth,surf_crev_depth=surf_crev_depth,tol=2*tol,crack_spacing=crevasse_spacing)
mesh1=make_mesh.make_rect_cracks(bot,surf,length,dz,bot_crev_depth=bot_crev_depth,surf_crev_depth=surf_crev_depth,tol=tol,crack_spacing=crevasse_spacing)
"""
#frac = 1/S0*np.pi/2*1.05

#bot_crev_depth =  bot + ice_thick*frac
bot_crev_depth =  bot + stress_bot_zero*ice_thick
surf_crev_depth = surf - stress_surf_zero*ice_thick*0

#bot_crev_depth =  bot + rb_best*ice_thick
surf_crev_depth = surf
#mesh1=make_mesh.make_rect_cracks(bot,surf,length,dz,bot_crev_depth=bot_crev_depth,surf_crev_depth=surf_crev_depth,tol=tol,crack_spacing=crevasse_spacing)
#mesh1=make_mesh.many_cracks(bot,surf,length,dz,bot_crev_depth=bot_crev_depth,surf_crev_depth=surf_crev_depth,tol=tol,crack_spacing=crevasse_spacing)
#mesh1=make_mesh.cracked_mesh(bot,surf,length,dz,bot_crev_depth=bot_crev_depth,surf_crev_depth=surf_crev_depth,tol=tol)
#mesh1=make_mesh.make_mesh_with_cracks(bot,surf,length,dz,bot_crev_depth=bot_crev_depth,surf_crev_depth=surf_crev_depth,tol=2*tol,crack_spacing=crevasse_spacing)
#mesh1=make_mesh.make_variable_ice_thick_with_cracks(bot,surf,length,dz,bot_crev_depth=bot_crev_depth,surf_crev_depth=surf_crev_depth,tol=tol,crack_spacing=crevasse_spacing,slope=slope)
if crev_pos == crevasse_spacing/2:#crevasse_spacing/2:
    mesh1=make_mesh.make_mesh_with_cracks(bot,surf,length,dz,bot_crev_depth=bot_crev_depth,surf_crev_depth=surf_crev_depth,tol=2*tol,crack_spacing=crevasse_spacing)
    #mesh1=make_mesh.make_rect_cracks(bot,surf,length,dz,bot_crev_depth=bot_crev_depth,surf_crev_depth=surf_crev_depth,tol=tol,crack_spacing=crevasse_spacing)
else:
    mesh1=make_mesh.many_cracks(bot,surf,length,dz,bot_crev_depth=bot_crev_depth,surf_crev_depth=surf_crev_depth,tol=2*tol,crack_spacing=crevasse_spacing)
pres,u,sigma_xx,sigma_zz,Txz,energy = crack_solve.solve_elastic(mesh1,strain,surf,bot,length,mu,tol=eps,head=head,stress_bc=stress_bc_flag,dKbu=dKbu,water_bc=water_bc)
txx = 2*mu*strain
Vdg = FunctionSpace(mesh1, 'DG',1)
ice_pressure = project(Expression("-(A*(surf-x[1])-2*txx)",A=rho_i*g,surf=surf,H=surf-bot,txx=txx,surf_crev_depth=surf_crev_depth,degree=1),Vdg)


#s_bot= sigma_xx(crev_pos,bot_crev_depth+tol)
#s_surf= sigma_xx(crev_pos,surf_crev_depth-tol)
#print('Stress at bottom crevasse tip',sigma_xx(crev_pos,bot_crev_depth+eps)/1e3,'kPa','Stress at surface crevasse tip',sigma_xx(crev_pos,surf_crev_depth-eps)/1e3,'kPa','sigma_zz',sigma_zz(crev_pos,surf_crev_depth-eps)/1e3,'kPa')
#print('KI at bottom crevasse tip',KI_b/1e3,'kPa m^1/2')

#print('Best guess crevasse penetration ratio:')
#print('Crevasse penetration ratio', 1-(surf_crev_depth-bot_crev_depth)/ice_thick,'Surface crevasse ratio',(surf-surf_crev_depth)/ice_thick,'Bottom crevasse ratio', (-bot+bot_crev_depth)/ice_thick)




plt.clf()
c=plot(sigma_xx,levels =np.linspace(-0.2e6,0.2e6,101) ,cmap="RdBu_r",extend='both');
#c=plot(sigma_xx,cmap="RdBu_r");
fig=plt.gcf()
plt.xlabel('m');plt.ylabel('m')
cbar = fig.colorbar(c, ticks=[-0.2e6, 0, 0.2e6],extend='both')
cbar.ax.set_yticklabels(['-200 kPa', '0 kPa', '200 kPa']) 
plt.plot([crev_pos,crev_pos],[bot+crev_pos*slope,bot_crev_depth],'k')
plt.plot([crev_pos,crev_pos],[surf,surf_crev_depth],'k')
#plt.plot([crev_pos+crevasse_spacing,crev_pos+crevasse_spacing],[bot+slope,bot+stress_bot_zero*ice_thick],color='gray')
#plt.plot([length-crevasse_spacing,length-crevasse_spacing],[bot,bot+rb_best*ice_thick],color='gray')
plt.plot([0,length],[bot+1/S0*ice_thick*rho_i/rho_w,bot+1/S0*ice_thick*rho_i/rho_w],'--r')
plt.plot([0,length],[bot+(1 - np.sqrt((S0 - 2)/S0))*ice_thick*rho_i/rho_w,bot+(1 - np.sqrt((S0 - 2)/S0))*ice_thick*rho_i/rho_w],'--b')

plt.title(r"$\sigma_{xx}+P_w$")
#print('sigma_zz',sigma_zz(crev_pos,surf_crev_depth-eps)/1e3,'kPa')
#plt.plot([0,0],[surf,surf_crev_depth],'r',linewidth=4)
#plt.plot([length,length],[surf,surf_crev_depth],'r',linewidth=4)
#plt.plot([0,0],[bot,bot_crev_depth],'r',linewidth=4)
#plt.plot([length,length],[bot,bot_crev_depth],'r',linewidth=4)

#plt.clf()
#plt.plot(rt,E,'ok')
