"""
Plot effective stress for different boundary conditions for Bassis (2026), Nye is right!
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
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib.patches as patches
plt.rcParams.update({'font.size': 10})

# Adjustable parameters
S0 = 2.0# stability parameter
# Define density of ice, ocean water and gravity
rho_i = 910.0  #kg/m^3
rho_w = 1020.0 # kg/m^3
g = 9.81 # m/s^2
dKbdu = 0.0 # We don't need to use this now

# Define material properties
E = 1.0E9   # Young's modulus
nu = 0.5 # Poisson's ratio
mu = E / (2.0*(1.0 + nu))

ice_thick = 400.0 # ice thickness (meters)
crevasse_spacing = ice_thick/2 # spacing between crevasses
length = ice_thick*8 # This can be adjusted but keep it modest for visual purposes

# Define mesh properties
bot = -rho_i/rho_w*ice_thick # bottom of ice shelf
surf = (1-rho_i/rho_w)*ice_thick # top of ice shelf



# Deviatoric stress and strain associated with S0
strain=(rho_i*g*(1-rho_i/rho_w)*ice_thick/(4*mu*S0))
txx = 2*mu*strain

# Crevasse penetration depth (between 0 and 1)
frac=0.25 # Adjust deeper or shallower 

bot_crev_depth = bot + frac*ice_thick#*rho_i/rho_w*ice_thick
surf_crev_depth = surf

eps = 1e-7 # Tolerance for FENICS boundary 
tol = 1e-6 # Inituak width of crevasses, set to a small number that is larger than eps
dz = ice_thick/10.0/2 # Element size


# Create two meshes
# Mesh with crevasses located at x=0, w, 2w, . . . L
mesh2=make_mesh.many_cracks(bot,surf,length,dz,bot_crev_depth=bot_crev_depth,surf_crev_depth=surf_crev_depth,tol=tol,crack_spacing=crevasse_spacing)   
# Mesh with crevasses located at x=w/2, 3w/2, . . . L-w/2
mesh1=make_mesh.make_mesh_with_cracks(bot,surf,length,dz,bot_crev_depth=bot_crev_depth,surf_crev_depth=surf_crev_depth,tol=tol,crack_spacing=crevasse_spacing)

# Helper function to draw crevasses 
def plot_crev(ax,crev_spacing,start):
    crev = np.arange(start,length+crev_spacing/2,crev_spacing)
    for crev_pos in crev:
        ax.plot([crev_pos,crev_pos],[bot,bot_crev_depth],color='gray')


def plot_stress(ax,mesh,crevasse_spacing,start,label,stress_bc,title,color,xlabel=''):
    """
    Helper function to create contour plots for different boundary conditions
    """
    if stress_bc=='displacement':
        stress_bc_flag = False
        water_bc = False
    elif stress_bc=='water':
        stress_bc_flag = True
        water_bc = True
    elif stress_bc=='traction':
         stress_bc_flag = True
         water_bc = False
    pres,u,sigma_xx,sigma_zz,Txz,energy = crack_solve.solve_elastic(mesh,strain,surf,bot,length,mu,tol=eps,head=0,stress_bc=stress_bc_flag,surf_crev_depth=surf_crev_depth,bot_crev_depth=bot_crev_depth,dKbu=0,water_bc=water_bc)
    # I am going to extra the horizontal stress located in a column starting at x=start+crevasse_spacing
    zz=np.linspace(bot,surf,101)
    xpos = start+crevasse_spacing/2
    sigma_col = []
    for z in zz:
       point = (xpos,z)
       sigma_col.append(sigma_xx(point))
    sigma_col=np.array(sigma_col)

    c=plot(sigma_xx,levels =np.linspace(-0.2e6,0.2e6,101),cmap="RdBu_r",extend='both',subplot=ax)
    c.set_rasterized(True)
    c.set_edgecolor("face")
    c.set_linewidth(0.5)
    #ax.set_xlabel('m')
    #ax.set_ylabel('m')
    ax.set_axis_off()
    ax.text(0,surf+30,label,fontweight='bold') 
    plot_crev(ax,crevasse_spacing,start=start)

    # Plot the vertical distribution of stress
    divider = make_axes_locatable(ax)
    ax1b = divider.append_axes("right", size="10%", pad=0.1, sharey=ax)
    plot_col(zz,sigma_col,ax1b,color=color)
    fig.canvas.draw()
    ax1b.set_box_aspect(ax.get_box_aspect())
    ax1b.set_title(xlabel)
    plot_ylabel(ax)
    ax.set_title(title,color=color)

    add_col(ax,xpos)
    return c

def plot_col(z,sigma_col,ax,color):
    # Analytic stress
    sigma_ana = 2*txx-rho_i*g*(surf-z)-rho_w*g*z*(z<0)
    ax.plot(sigma_col/1e3,z,color=color,linewidth=2)
    ax.plot(sigma_ana/1e3,z,color='gold',linestyle='--',linewidth=2,zorder=10)
    ax.yaxis.set_ticks([])
    ax.spines[['top', 'right','left']].set_visible(False)
    ax.set_xticks([-0.2e3, 0.2e3])


def plot_ylabel(ax):
    # Helper function to create y scale bars for plots
    ax.annotate(text='', xy=(-40,bot), xytext=(-40, surf),arrowprops=dict(arrowstyle='<->', color='k', lw=2),annotation_clip=False) 
    ax.text(-145,0.5*(bot+surf),'$H$',verticalalignment='center')
    #ax.text(length*1.01,0.5*(bot+surf),'displacement',verticalalignment='center',color='dodgerblue',weight='bold')


def add_col(ax,xpos):
    width = 30.0
    height = surf-bot
    xloc = xpos-width 
    yloc = bot
    rect = patches.Rectangle((xloc, yloc), width, height, color='gray', alpha=0.25)
    ax.add_patch(rect)

# Create figure dimensions
plt.close('all')
width = 240  # Two column width in points
width_in = width / 72.27 # Convert to inches
height_in = 3*1.618/2
fig=plt.figure(figsize=(width_in*2, height_in*2))
#ax1=plt.subplot(4,1,1)
# Create complicated array of plots . . .
gs =fig.add_gridspec(4, 10)

# Now we plot the water pressure boundary conditions
ax1a=fig.add_subplot(gs[0, 0::])
ax1a.set_aspect('equal', adjustable='box')
c=plot_stress(ax1a,mesh1,crevasse_spacing,start=crevasse_spacing/2,label='a',stress_bc='water',xlabel=r'$\sigma_{xx}^{eff}$ (kPa)',
                        title='water pressure',color='firebrick')

ax1b=fig.add_subplot(gs[1, 0::])
ax1b.set_aspect('equal', adjustable='box')
c=plot_stress(ax1b,mesh1,crevasse_spacing,start=crevasse_spacing/2,label='b',stress_bc='traction',
                        title='traction',color='gray')


ax1c=fig.add_subplot(gs[2, 0::])
ax1c.set_aspect('equal', adjustable='box')
c=plot_stress(ax1c,mesh1,crevasse_spacing,start=crevasse_spacing/2,label='c',stress_bc='displacement',
                        title='displacement',color='dodgerblue')

ax1d=fig.add_subplot(gs[3, 0::])
ax1d.set_aspect('equal', adjustable='box')
c=plot_stress(ax1d,mesh2,crevasse_spacing,start=0,label='d',stress_bc='traction',
                        title='traction/offset',color='k')


ax1d.annotate(text='', xy=(length, bot-30), xytext=(0, bot-30),arrowprops=dict(arrowstyle='<->', color='k', lw=2),annotation_clip=False) 
ax1d.text(length/2,bot-120,r'$8H$',horizontalalignment='center')


cbar_ax = fig.add_axes([0.15, 0.05, 1-0.4, 0.02])
cbar = plt.colorbar(c, cax=cbar_ax,ticks=[-0.2e6, 0, 0.2e6],extend='both',orientation='horizontal')
cbar.ax.set_xticklabels(['-200 kPa', '0 kPa', '200 kPa']) 
