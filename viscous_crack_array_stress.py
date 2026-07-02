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
S0 = 1.5 # stability parameter
# Define density of ice, ocean water and gravity
rho_i = 910.0  #kg/m^3
rho_w = 1020.0 # kg/m^3
g = 9.81 # m/s^2

ice_thick = 400.0 # ice thickness (meters)
crevasse_spacing = ice_thick*4 # spacing between crevasses
length = ice_thick*12

# Define mesh 
bot = -rho_i/rho_w*ice_thick # bottom of ice shelf
surf = (1-rho_i/rho_w)*ice_thick # top of ice shelf


head=bot # Hydrolic head (set to large negative number for no water in surface crevasses)



# Define material properties
# Define material properties
B = 1.0E8   

# Need to define displacement at left and right boundaries based on the stability number
strain_rate=(rho_i*g*(1-rho_i/rho_w)*ice_thick/(2*B*S0))**3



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


n = 10
#bot_crev_depth_ref = 217.0
#surf_crev_depth_ref = 32.15

bot_crev =  bot  + np.array([bot_crev_depth_ref*0.5,bot_crev_depth_ref,bot_crev_depth_ref*1.1,bot_crev_depth_ref*1.15])
surf_crev = surf - np.array([surf_crev_depth_ref*0.1,surf_crev_depth_ref,surf_crev_depth_ref*1.25,surf_crev_depth_ref*1.5]) 


frac = np.linspace(0.5,1.75,n)
#surf_crev_depth_ref = 10.9
#bot_crev_depth_ref =  216.7


bot_crev =  bot  + frac*bot_crev_depth_ref
surf_crev = surf - frac*surf_crev_depth_ref*0

tol = 1e-8
stress_bot = []
stress_surf = []
KI_bot = []
KI_surf = []
rs = []
rb = []
dz = ice_thick/10.0
crev_pos = crevasse_spacing/2
#crev_pos = length/2
#crev_pos = 0.0
stress_bc_flag = False
water_bc = False
E = []
for bot_crev_depth,surf_crev_depth in zip(bot_crev,surf_crev):
    #print(bot_crev_depth,surf_crev_depth)
    #mesh1=make_mesh.periodic_cracked_mesh(bot,surf,length,dz,bot_crev_depth=bot_crev_depth,surf_crev_depth=surf_crev_depth,tol=tol*10)
    
    #  Apply stress bc at location of crack
    #mesh1=make_mesh.many_cracks(bot,surf,length,dz,bot_crev_depth=bot_crev_depth,surf_crev_depth=surf_crev_depth,tol=2*tol,crack_spacing=crevasse_spacing)
    # Appply stress bc away from location of crack
    if crev_pos == crevasse_spacing/2:
        mesh1=make_mesh.make_mesh_with_cracks(bot,surf,length,dz,bot_crev_depth=bot_crev_depth,surf_crev_depth=surf_crev_depth,tol=2*tol,crack_spacing=crevasse_spacing)
    else:
        mesh1=make_mesh.many_cracks(bot,surf,length,dz,bot_crev_depth=bot_crev_depth,surf_crev_depth=surf_crev_depth,tol=2*tol,crack_spacing=crevasse_spacing)
        #mesh1=make_mesh.many_cracks_surface(bot,surf,length,dz,bot_crev_depth=bot_crev_depth,surf_crev_depth=surf_crev_depth,tol=2*tol,crack_spacing=crevasse_spacing)


    
    pres,u,sigma_xx,sigma_zz,Txz,energy = crack_solve.solve_viscous(mesh1,strain_rate,surf,bot,length,B=B,tol=tol,stress_bc=stress_bc_flag,water_bc=water_bc)
    
    #KI_bot.append(crack_solve.get_KI(mu,crev_pos,bot_crev_depth,u,mesh1,bot_crev=True,tol=tol))
    #if surf_crev_depth_ref>ice_thick/100:
    #KI_surf.append(crack_solve.get_KI(mu,length/2,surf_crev_depth,u,mesh1,bot_crev=False,tol=tol))
    #else:#
    #    KI_surf.append(0.0)
    stress_bot.append(sigma_xx(crev_pos,bot_crev_depth+tol))
    stress_surf.append(sigma_xx(crev_pos,surf_crev_depth-tol))
    print('Stress at bottom crevasse tip',sigma_xx(length/2,bot_crev_depth+tol)/1e3,'kPa','Stress at surface crevasse tip',sigma_xx(length/2,surf_crev_depth-tol)/1e3,'kPa')
    #print('KI at bottom crevasse tip',KI_bot[-1]/1e3,'kPa m^1/2','KI at surface crevasse tip',KI_surf[-1]/1e3,'kPa m^1/2')
    print('Crevasse penetration ratio', 1-(surf_crev_depth-bot_crev_depth)/ice_thick,'Surface crevasse ratio',(surf-surf_crev_depth)/ice_thick,'Bottom crevasse ratio', (-bot+bot_crev_depth)/ice_thick)
    rs.append((surf-surf_crev_depth)/ice_thick)
    rb.append((bot_crev_depth-bot)/ice_thick)
    if stress_bot[-1]<0:
        break



polynomial = interp1d(stress_bot, rb,kind='linear')
stress_bot_zero = polynomial(0.0)



bot_crev_depth =  bot + stress_bot_zero*ice_thick
surf_crev_depth = surf

print('Best guess crevasse penetration ratio:')
print('Crevasse penetration ratio', 1-(surf_crev_depth-bot_crev_depth)/ice_thick,'Surface crevasse ratio',(surf-surf_crev_depth)/ice_thick,'Bottom crevasse ratio', (-bot+bot_crev_depth)/ice_thick)