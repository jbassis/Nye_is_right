import pygmsh
import gmsh
import meshio
from   fenics import *
import dolfin
import numpy as np


def cracked_mesh(bot,surf,length,ms,bot_crev_depth=0,surf_crev_depth=0.0,tol=1e-8):
    gmsh.initialize()
    gmsh.model.add("TestModel")
    gmsh.option.setNumber("General.Terminal", 0)

    thick = surf-bot
    #ms_crack = thick/500
    ms_crack = np.minimum(thick/1000,ms)
    ms_out = ms*5
    #ms_crack=ms


    # First point on lower left corner
    if length>thick:
        gmsh.model.geo.addPoint(0, bot, 0, ms_out , 1)
    else:
         gmsh.model.geo.addPoint(0, bot, 0, ms, 1)
         
    # Triangular notch
    #gmsh.model.geo.addPoint(length/2-0.1*10,bot,0,ms/5,2)
    #gmsh.model.geo.addPoint(length/2,bot_crev_depth,0,ms/5,3)
    #gmsh.model.geo.addPoint(length/2+0.1*10,bot,0,ms/5,4)
    gmsh.model.geo.addPoint(length/2-ms_out ,bot,0,ms,11)
    gmsh.model.geo.addPoint(length/2-tol,bot,0,ms_crack,2)
    gmsh.model.geo.addPoint(length/2,bot_crev_depth,0,ms_crack,3)
    gmsh.model.geo.addPoint(length/2+tol,bot,0,ms_crack,4)
    gmsh.model.geo.addPoint(length/2+ms_out ,bot,0,ms,40)
    
    if length>thick:
        gmsh.model.geo.addPoint(length, bot, 0, ms_out , 5)
        gmsh.model.geo.addPoint(length, surf, 0, ms_out , 6)
    else:
        gmsh.model.geo.addPoint(length, bot, 0, ms, 5)
        gmsh.model.geo.addPoint(length, surf, 0, ms, 6) 
    # Triangular surface notch
    #gmsh.model.geo.addPoint(length/2+0.1, surf, 0, ms/5, 7)
    #gmsh.model.geo.addPoint(length/2, surf_crev_depth, 0, ms/5, 8)
    #gmsh.model.geo.addPoint(length/2-0.1, surf, 0, ms/5, 9)
    gmsh.model.geo.addPoint(length/2+ms_out , surf, 0, ms, 60)
    gmsh.model.geo.addPoint(length/2+tol, surf, 0, ms_crack, 7)
    gmsh.model.geo.addPoint(length/2, surf_crev_depth, 0, ms_crack, 8)
    gmsh.model.geo.addPoint(length/2-tol, surf, 0, ms_crack, 9)
    gmsh.model.geo.addPoint(length/2-ms_out , surf, 0, ms, 90)

    if length>thick:
        gmsh.model.geo.addPoint(0, surf, 0, ms_out, 10)
    else:
        gmsh.model.geo.addPoint(0, surf, 0, ms, 10) 

    # square (plate) lines
    gmsh.model.geo.addLine(1, 11, 1)

    gmsh.model.geo.addLine(11, 2, 2)
    gmsh.model.geo.addLine(2, 3, 3)
    gmsh.model.geo.addLine(3, 4, 4)

    gmsh.model.geo.addLine(4, 40, 5)
    gmsh.model.geo.addLine(40, 5, 6)

    gmsh.model.geo.addLine(5, 6, 7)

    gmsh.model.geo.addLine(6, 60, 8)

    gmsh.model.geo.addLine(60, 7, 9)
    gmsh.model.geo.addLine(7, 8, 10)
    gmsh.model.geo.addLine(8, 9, 11)

    gmsh.model.geo.addLine(9, 90, 12)

    gmsh.model.geo.addLine(90, 10, 13)
    gmsh.model.geo.addLine(10, 1, 14)


    # square (plate) curve loop
    gmsh.model.geo.addCurveLoop([1, 2, 3, 4, 5, 6, 7, 8, 9, 10,11,12,13,14], 1)

    # square (plate) surface
    s = gmsh.model.geo.addPlaneSurface([1])



    # synchronize
    gmsh.model.geo.synchronize()

    # embed "crack" on plate
    #gmsh.model.mesh.embed(1, [l], 2, s)

    # generate mesh
    gmsh.model.mesh.generate(2)
    path1 = 'ice_shelf_crack.msh'
    path2 = 'ice_shelf_crack.xdmf'
    gmsh.write(path1)

    # Too display the mesh . . .
    #gmsh.fltk.run()

    gmsh.finalize()
    mesh_from_file = meshio.read(path1)
    triangle_mesh = meshio.read(path1)
    meshio.write(path2, meshio.Mesh(points=triangle_mesh.points[:,:2],cells={"triangle": triangle_mesh.cells_dict["triangle"]}))
    mesh = Mesh()
    with XDMFFile(path2) as infile:
            infile.read(mesh)
    return mesh


def periodic_cracked_mesh(bot,surf,length,ms,bot_crev_depth=0,surf_crev_depth=0.0,tol=1e-8,crack_offset=0.0):
    """
    Create mesh with three cracks
    """
    gmsh.initialize()
    gmsh.model.add("TestModel")
    gmsh.option.setNumber("General.Terminal", 0)

    thick = surf-bot
    ms_crack = np.minimum(thick/500,ms)

    #ms = thick/100

    crack_pos=length/2-crack_offset
    
    gmsh.model.geo.addPoint(0, bot_crev_depth, 0, ms_crack, 1)
    gmsh.model.geo.addPoint(tol,bot,0,ms,2)
    
    
    gmsh.model.geo.addPoint(crack_pos-tol,bot,0,ms,3)
    gmsh.model.geo.addPoint(crack_pos,bot_crev_depth,0,ms_crack,4)
    gmsh.model.geo.addPoint(crack_pos+tol,bot,0,ms,5)

    
    gmsh.model.geo.addPoint(length-tol,bot,0,ms,6)
    gmsh.model.geo.addPoint(length,bot_crev_depth,0,ms_crack,7)
    gmsh.model.geo.addPoint(length,surf_crev_depth,0,ms_crack,8)
    gmsh.model.geo.addPoint(length-tol,surf,0,ms,9)

    gmsh.model.geo.addPoint(crack_pos+tol,surf,0,ms,10)
    gmsh.model.geo.addPoint(crack_pos,surf_crev_depth,0,ms_crack,11)
    gmsh.model.geo.addPoint(crack_pos-tol,surf,0,ms,12)
    gmsh.model.geo.addPoint(tol,surf,0,ms,13)
    #gmsh.model.geo.addPoint(tol,surf_crev_depth,0,ms,14)

    gmsh.model.geo.addPoint(0,surf_crev_depth,0,ms_crack,14)


         
    
    # square (plate) lines
    gmsh.model.geo.addLine(1, 2, 1)
    gmsh.model.geo.addLine(2, 3, 2)
    gmsh.model.geo.addLine(3, 4, 3)
    gmsh.model.geo.addLine(4, 5, 4)
    gmsh.model.geo.addLine(5, 6, 5)
    gmsh.model.geo.addLine(6, 7, 6)
    gmsh.model.geo.addLine(7, 8, 7)
    gmsh.model.geo.addLine(8, 9, 8)
    gmsh.model.geo.addLine(9, 10, 9)
    gmsh.model.geo.addLine(10, 11, 10)
    gmsh.model.geo.addLine(11,12, 11)
    gmsh.model.geo.addLine(12, 13, 12)
    gmsh.model.geo.addLine(13, 14, 13)
    gmsh.model.geo.addLine(14, 1, 14)


    # square (plate) curve loop
    gmsh.model.geo.addCurveLoop([1, 2, 3, 4, 5, 6, 7, 8, 9, 10,11,12,13,14], 1)

    # square (plate) surface
    s = gmsh.model.geo.addPlaneSurface([1])



    # synchronize
    gmsh.model.geo.synchronize()

    # embed "crack" on plate
    #gmsh.model.mesh.embed(1, [l], 2, s)

    # generate mesh
    gmsh.model.mesh.generate(2)
    path1 = 'ice_shelf_crack.msh'
    path2 = 'ice_shelf_crack.xdmf'
    gmsh.write(path1)

    # Too display the mesh . . .
    #gmsh.fltk.run()

    gmsh.finalize()
    mesh_from_file = meshio.read(path1)
    triangle_mesh = meshio.read(path1)
    meshio.write(path2, meshio.Mesh(points=triangle_mesh.points[:,:2],cells={"triangle": triangle_mesh.cells_dict["triangle"]}))
    mesh = Mesh()
    with XDMFFile(path2) as infile:
            infile.read(mesh)
    return mesh




def many_cracks(bot,surf,length,ms,bot_crev_depth=0,surf_crev_depth=0.0,tol=1e-8,crack_spacing=10):
    """
    Create mesh with three cracks
    """
    gmsh.initialize()
    gmsh.model.add("TestModel")
    gmsh.option.setNumber("General.Terminal", 0)

    thick = surf-bot
    ms_crack = np.minimum(thick/300,ms)
    #ms_crack = np.minimum(ms,ms)

    ms_crack = ms/4

    bot_crev_depth = np.minimum(bot_crev_depth,surf_crev_depth)

    crack_pos=np.arange(0,length+crack_spacing,crack_spacing)
    #crack_pos = crack_pos[0:-1]
    id = 1

    # Add bottom crevasses to domain
    for crack in crack_pos:
         #if crack==0:
         #    gmsh.model.geo.addPoint(0, bot_crev_depth, 0, ms, id) 
         #    id = id+1
         #    gmsh.model.geo.addPoint(tol, bot, 0, ms, id)  
         #    id = id+1
         if crack>tol:
            gmsh.model.geo.addPoint(crack-tol, bot, 0, ms, id)
            id = id+1
         #if crack<length:
         gmsh.model.geo.addPoint(crack, bot_crev_depth, 0, ms_crack, id)
         #else:
         #   gmsh.model.geo.addPoint(length, bot, 0, ms_crack, id) 
         id = id+1
         if crack<length-tol:
            gmsh.model.geo.addPoint(crack+tol, bot, 0, ms, id)
            id +=1
   
    # Add surface crevasses to domain
    for crack in crack_pos[::-1]:
         if crack<length-tol:
            gmsh.model.geo.addPoint(crack+tol, surf, 0, ms, id)
            id +=1
         #if crack<length:
         gmsh.model.geo.addPoint(crack, surf_crev_depth, 0, ms_crack, id)
         # else:
         #    gmsh.model.geo.addPoint(length, surf, 0, ms_crack, id) 
         id = id+1
         if crack>tol:
            gmsh.model.geo.addPoint(crack-tol, surf, 0, ms, id)
            id = id+1
         #if crack==0:
         #   gmsh.model.geo.addPoint(tol, surf_crev_depth, 0, ms, id)   
         #   id = id+1
         #   gmsh.model.geo.addPoint(0, surf, 0, ms, id) 
         #   id = id+1

     # Remove 1 id number because we added an extra one at the end
    id = id-1
    id_line = 1
    index = []
    for i in range(id-1):
         #if i<id+1:
         gmsh.model.geo.addLine(i+1, i+2, id_line)
         index.append(id_line)
         #else:
         #   gmsh.model.geo.addLine(i+1, 1, id_line)
         id_line +=1
    
    gmsh.model.geo.addLine(id, 1, id_line)
    index.append(id_line)
         
         
         
         


    # square (plate) curve loop
    gmsh.model.geo.addCurveLoop(index, 1)

    # square (plate) surface
    s = gmsh.model.geo.addPlaneSurface([1])



    # synchronize
    gmsh.model.geo.synchronize()

    # embed "crack" on plate
    #gmsh.model.mesh.embed(1, [l], 2, s)

    # generate mesh
    gmsh.model.mesh.generate(2)
    path1 = 'ice_shelf_crack.msh'
    path2 = 'ice_shelf_crack.xdmf'
    gmsh.write(path1)

    # Too display the mesh . . .
    #gmsh.fltk.run()

    gmsh.finalize()
    mesh_from_file = meshio.read(path1)
    triangle_mesh = meshio.read(path1)
    meshio.write(path2, meshio.Mesh(points=triangle_mesh.points[:,:2],cells={"triangle": triangle_mesh.cells_dict["triangle"]}))
    mesh = Mesh()
    with XDMFFile(path2) as infile:
            infile.read(mesh)
    return mesh




def make_mesh_with_cracks(bot,surf,length,ms,bot_crev_depth=0,surf_crev_depth=0.0,tol=1e-8,crack_spacing=10):
    """
    Create mesh with three cracks
    """
    gmsh.initialize()
    gmsh.model.add("TestModel")
    gmsh.option.setNumber("General.Terminal", 0)

    thick = surf-bot

    bot_crev_depth = np.minimum(bot_crev_depth,surf_crev_depth)-1.0

    ms_crack = np.minimum(thick/300,ms)
    #ms_crack = np.minimum(ms,ms)

    ms_crack = ms/2

    crack_pos=np.arange(0,length+crack_spacing,crack_spacing)+crack_spacing/2
    crack_pos = crack_pos[0:-1]
    id = 1

    # Start at 0
    
    gmsh.model.geo.addPoint(0, bot, 0, ms, id) 
    id = id+1

    # Add bottom crevasses to domain
    for crack in crack_pos:
         if crack>tol:
            gmsh.model.geo.addPoint(crack-tol, bot, 0, ms, id)
            id = id+1
         if crack<length:
            gmsh.model.geo.addPoint(crack, bot_crev_depth, 0, ms_crack, id)
         else:
            gmsh.model.geo.addPoint(length, bot, 0, ms_crack, id) 
         id = id+1
         if crack<length-tol:
            gmsh.model.geo.addPoint(crack+tol, bot, 0, ms, id)
            id +=1
    
    gmsh.model.geo.addPoint(length, bot, 0, ms, id)
    id+=1
    gmsh.model.geo.addPoint(length,surf,0,ms,id)
    id+=1

    # Add surface crevasses to domain
    if surf_crev_depth<surf:
        for crack in crack_pos[::-1]:
            if crack<length-tol:
                gmsh.model.geo.addPoint(crack+tol, surf, 0, ms, id)
                id +=1
            if crack<length:
                gmsh.model.geo.addPoint(crack, surf_crev_depth, 0, ms_crack, id)
            else:
                gmsh.model.geo.addPoint(length, surf, 0, ms_crack, id) 
            id = id+1
            if crack>tol:
                gmsh.model.geo.addPoint(crack-tol, surf, 0, ms, id)
                id = id+1
            
        
    gmsh.model.geo.addPoint(0, surf, 0, ms, id) 
    id = id+1

     # Remove 1 id number because we added an extra one at the end
    id = id-1
    id_line = 1
    index = []
    for i in range(id-1):
         #if i<id+1:
         gmsh.model.geo.addLine(i+1, i+2, id_line)
         index.append(id_line)
         #else:
         #   gmsh.model.geo.addLine(i+1, 1, id_line)
         id_line +=1
    
    gmsh.model.geo.addLine(id, 1, id_line)
    index.append(id_line)
         
         
         
         


    # square (plate) curve loop
    gmsh.model.geo.addCurveLoop(index, 1)

    # square (plate) surface
    s = gmsh.model.geo.addPlaneSurface([1])



    # synchronize
    gmsh.model.geo.synchronize()

    # embed "crack" on plate
    #gmsh.model.mesh.embed(1, [l], 2, s)

    # generate mesh
    gmsh.model.mesh.generate(2)
    path1 = 'ice_shelf_crack.msh'
    path2 = 'ice_shelf_crack.xdmf'
    gmsh.write(path1)

    # Too display the mesh . . .
    #gmsh.fltk.run()

    gmsh.finalize()
    mesh_from_file = meshio.read(path1)
    triangle_mesh = meshio.read(path1)
    meshio.write(path2, meshio.Mesh(points=triangle_mesh.points[:,:2],cells={"triangle": triangle_mesh.cells_dict["triangle"]}))
    mesh = Mesh()
    with XDMFFile(path2) as infile:
            infile.read(mesh)
    return mesh




def make_rect_cracks(bot,surf,length,ms,bot_crev_depth=0,surf_crev_depth=0.0,tol=1e-8,crack_spacing=10):
    """
    Create mesh with three cracks
    """
    gmsh.initialize()
    gmsh.model.add("TestModel")
    gmsh.option.setNumber("General.Terminal", 0)

    bot_crev_depth = np.minimum(bot_crev_depth,surf_crev_depth)-1.0
    #surf_crev_depth = np.maximum(surf_crev_depth,bot_crev_depth)

    thick = surf-bot
    ms_crack = np.minimum(thick/300,ms)
    #ms_crack = np.minimum(ms,ms)

    ms_crack = ms

    crack_pos=np.arange(0,length+crack_spacing,crack_spacing)+crack_spacing/2
    crack_pos = crack_pos[0:-1]
    
    #crack_pos = crack_pos[crack_pos<length/2]
    id = 1

    xpts = []
    zpts = []


    # Start at 0
    gmsh.model.geo.addPoint(0, bot, 0, ms, id) 
    xpts.append(0)
    zpts.append(bot)
    id = id+1
    # Add bottom crevasses to domain
    if bot_crev_depth>(bot+1.0):
        for crack in crack_pos:
            if crack>tol:
                gmsh.model.geo.addPoint(crack-tol, bot, 0, ms, id)
                xpts.append(crack-tol)
                zpts.append(bot)
                id = id+1
                gmsh.model.geo.addPoint(crack-tol, bot_crev_depth, 0, ms_crack, id)
                xpts.append(crack-tol)
                zpts.append(bot_crev_depth)
                id = id+1
            if crack<length+tol:
                gmsh.model.geo.addPoint(crack+tol, bot_crev_depth, 0, ms_crack, id)
                xpts.append(crack+tol)
                zpts.append(bot_crev_depth)
                id = id+1
                gmsh.model.geo.addPoint(crack+tol, bot, 0, ms, id)
                xpts.append(crack+tol)
                zpts.append(bot)
                id = id+1
            #else:
            #   gmsh.model.geo.addPoint(length, bot, 0, ms, id) 
            
            #if crack<length-tol:
            #   gmsh.model.geo.addPoint(crack+tol, bot, 0, ms, id)
            #   id +=1
    
    gmsh.model.geo.addPoint(length, bot, 0, ms, id)
    xpts.append(length)
    zpts.append(bot)
    id+=1
    gmsh.model.geo.addPoint(length,surf,0,ms,id)
    xpts.append(length)
    zpts.append(surf)
    id+=1

    # Add surface crevasses to domain
    if surf_crev_depth<(surf-1.0):
        for crack in crack_pos[::-1]:
            if crack<length-tol:
                gmsh.model.geo.addPoint(crack+tol, surf, 0, ms, id)
                xpts.append(crack+tol)
                zpts.append(surf)
                id +=1
                gmsh.model.geo.addPoint(crack+tol, surf_crev_depth, 0, ms_crack, id)
                xpts.append(crack+tol)
                zpts.append(surf_crev_depth)
                id +=1
            if crack<length:
                gmsh.model.geo.addPoint(crack-tol, surf_crev_depth, 0, ms_crack, id)
                xpts.append(crack-tol)
                zpts.append(surf_crev_depth)
                id +=1
                gmsh.model.geo.addPoint(crack-tol, surf, 0, ms_crack, id)
                xpts.append(crack-tol)
                zpts.append(surf)
                id+=1

        #     else:
        #        gmsh.model.geo.addPoint(length, surf, 0, ms_crack, id) 
        #     id = id+1
        #     if crack>tol:
        #        gmsh.model.geo.addPoint(crack-tol, surf, 0, ms, id)
        #        id = id+1
            
        
    gmsh.model.geo.addPoint(0, surf, 0, ms, id) 
    xpts.append(0)
    zpts.append(surf)
    #id = id+1
   
     # Remove 1 id number because we added an extra one at the end
    #id = id-1
    id_line = 1
    index = []
    for i in range(id-1):
         #if i<id+1:
         gmsh.model.geo.addLine(i+1, i+2, id_line)
         index.append(id_line)
         #else:
         #   gmsh.model.geo.addLine(i+1, 1, id_line)
         id_line +=1
    
    gmsh.model.geo.addLine(id, 1, id_line)
    index.append(id_line)
         
         
         
         


    # square (plate) curve loop
    gmsh.model.geo.addCurveLoop(index, 1)

    # square (plate) surface
    s = gmsh.model.geo.addPlaneSurface([1])



    # synchronize
    gmsh.model.geo.synchronize()

    # embed "crack" on plate
    #gmsh.model.mesh.embed(1, [l], 2, s)
    try:
        # generate mesh
        gmsh.model.mesh.generate(2)
        path1 = 'ice_shelf_crack.msh'
        path2 = 'ice_shelf_crack.xdmf'
        gmsh.write(path1)

        # Too display the mesh . . .
        #gmsh.fltk.run()

        gmsh.finalize()
        mesh_from_file = meshio.read(path1)
        triangle_mesh = meshio.read(path1)
        meshio.write(path2, meshio.Mesh(points=triangle_mesh.points[:,:2],cells={"triangle": triangle_mesh.cells_dict["triangle"]}))
        mesh = Mesh()
        with XDMFFile(path2) as infile:
                infile.read(mesh)
    except:
        gmsh.finalize()
        print("Could not generate mesh")
        return xpts,zpts
    return mesh





def make_offset_surf_and_bot_cracks(bot,surf,length,ms,bot_crev_depth=0,surf_crev_depth=0.0,tol=1e-8,crack_spacing=10):
    """
    Create mesh with three cracks
    """
    gmsh.initialize()
    gmsh.model.add("TestModel")
    gmsh.option.setNumber("General.Terminal", 0)

    thick = surf-bot
    ms_crack = np.minimum(thick/300,ms)
    #ms_crack = np.minimum(ms,ms)

    ms_crack = ms

    bot_crev_depth = np.minimum(bot_crev_depth,surf_crev_depth-1.0)

    crack_pos=np.arange(0,length+crack_spacing,crack_spacing)
    #crack_pos = crack_pos[0:-1]
    id = 1
    xpts = []
    ypts = []
    # Add bottom crevasses to domain
    for crack in crack_pos:
         #if crack==0:
         #    gmsh.model.geo.addPoint(0, bot_crev_depth, 0, ms, id) 
         #    id = id+1
         #    gmsh.model.geo.addPoint(tol, bot, 0, ms, id)  
         #    id = id+1
         if crack>tol:
            gmsh.model.geo.addPoint(crack-tol, bot, 0, ms, id)
            xpts.append(crack-tol)
            ypts.append(bot)
            id = id+1
         #if crack<length:
         gmsh.model.geo.addPoint(crack, bot_crev_depth, 0, ms_crack, id)
         xpts.append(crack)
         ypts.append(bot_crev_depth)
         #else:
         #   gmsh.model.geo.addPoint(length, bot, 0, ms_crack, id) 
         id = id+1
         if crack<length-tol:
            gmsh.model.geo.addPoint(crack+tol, bot, 0, ms, id)
            xpts.append(crack+tol)
            ypts.append(bot)
            id +=1

    # Offset surface cracks
    crack_pos=np.arange(0,length+crack_spacing,crack_spacing)-crack_spacing/2
    
    # Add point at surface (because we don't have a crack there anymore)
    gmsh.model.geo.addPoint(length, surf, 0, ms, id)
    xpts.append(length)
    ypts.append(surf)
    id+=1


    
    # Add surface crevasses to domain
    for crack in crack_pos[::-1][0:-1]:
         if crack<length-tol:
            gmsh.model.geo.addPoint(crack+tol, surf, 0, ms, id)
            xpts.append(crack+tol)
            ypts.append(surf)
            id +=1
         #if crack<length:
         gmsh.model.geo.addPoint(crack, surf_crev_depth, 0, ms_crack, id)
         xpts.append(crack)
         ypts.append(surf_crev_depth)
         # else:
         #    gmsh.model.geo.addPoint(length, surf, 0, ms_crack, id) 
         id = id+1
         if crack>tol:
            gmsh.model.geo.addPoint(crack-tol, surf, 0, ms, id)
            xpts.append(crack-tol)
            ypts.append(surf)
            id = id+1
         #if crack==0:
         #   gmsh.model.geo.addPoint(tol, surf_crev_depth, 0, ms, id)   
         #   id = id+1
         #   gmsh.model.geo.addPoint(0, surf, 0, ms, id) 
         #   id = id+1
    # Add point at surface (because we don't have a crack there anymore)
    gmsh.model.geo.addPoint(0, surf, 0, ms, id)
    xpts.append(0)
    ypts.append(surf)

    #import pylab as plt
    #plt.close('all')
    #plt.plot(xpts,ypts,'ok')
    #plt.plot(xpts,ypts,'k')
    #plt.pause(1e-3)
    # Remove 1 id number because we added an extra one at the end
    #id = id-1
    id_line = 1
    index = []
    for i in range(id-1):
         #if i<id+1:
         gmsh.model.geo.addLine(i+1, i+2, id_line)
         index.append(id_line)
         id_line +=1
    
    gmsh.model.geo.addLine(id, 1, id_line)
    index.append(id_line)
         
         
         
         


    # square (plate) curve loop
    gmsh.model.geo.addCurveLoop(index, 1)

    # square (plate) surface
    s = gmsh.model.geo.addPlaneSurface([1])



    # synchronize
    gmsh.model.geo.synchronize()

    # embed "crack" on plate
    #gmsh.model.mesh.embed(1, [l], 2, s)

    # generate mesh
    gmsh.model.mesh.generate(2)
    path1 = 'ice_shelf_crack.msh'
    path2 = 'ice_shelf_crack.xdmf'
    gmsh.write(path1)

    # Too display the mesh . . .
    #gmsh.fltk.run()

    gmsh.finalize()
    mesh_from_file = meshio.read(path1)
    triangle_mesh = meshio.read(path1)
    meshio.write(path2, meshio.Mesh(points=triangle_mesh.points[:,:2],cells={"triangle": triangle_mesh.cells_dict["triangle"]}))
    mesh = Mesh()
    with XDMFFile(path2) as infile:
            infile.read(mesh)
    return mesh


def make_hydrostatic_cracks(bot,surf,length,ms,bot_crev_depth=0,surf_crev_depth=0.0,tol=1e-8,crack_spacing=10):
    """
    Create mesh with three cracks
    """
    gmsh.initialize()
    gmsh.model.add("TestModel")
    gmsh.option.setNumber("General.Terminal", 0)

    rho_i = 910.0
    rho_w = 1020.0

    thick = surf-bot
   
    ms_crack = ms

    bot_crev_depth = np.minimum(bot_crev_depth,surf_crev_depth-1.0)

    crack_depth = (surf-surf_crev_depth) + (bot_crev_depth-bot)

    bot_crack_depth = rho_i/rho_w*crack_depth 
    surf_crack_depth = (1-rho_i/rho_w)*crack_depth 
    Nx = int(length/ms)
    x = np.linspace(0,length+ms,Nx)


    bot_crev = bot+bot_crack_depth*np.cos(np.pi*x/length)**2
    surf_crev = surf-surf_crack_depth*np.cos(np.pi*x/length)**2
    print(surf_crack_depth,bot_crack_depth)

   
    id = 1

    # Add bottom crevasses to domain
    for (xx,b) in zip(x,bot_crev):
        gmsh.model.geo.addPoint(xx, b, 0, ms, id)
        #print(xx,b,id)
        id+=1

         
    
    # Add surface crevasses to domain
    for (xx,s) in zip(x[::-1],surf_crev[::-1]):
        gmsh.model.geo.addPoint(xx, s, 0, ms, id)
        #print(xx,s,id)
        id +=1
        

    # Remove 1 id number because we added an extra one at the end
    id = id-1
    id_line = 1
    index = []
    for i in range(id-1):
         #if i<id+1:
         gmsh.model.geo.addLine(i+1, i+2, id_line)
         index.append(id_line)
         #else:
         #   gmsh.model.geo.addLine(i+1, 1, id_line)
         id_line +=1
    
    gmsh.model.geo.addLine(id, 1, id_line)
    index.append(id_line)
         
         
         
         


    # square (plate) curve loop
    gmsh.model.geo.addCurveLoop(index, 1)

    # square (plate) surface
    s = gmsh.model.geo.addPlaneSurface([1])



    # synchronize
    gmsh.model.geo.synchronize()

    # embed "crack" on plate
    #gmsh.model.mesh.embed(1, [l], 2, s)

    # generate mesh
    gmsh.model.mesh.generate(2)
    path1 = 'ice_shelf_crack.msh'
    path2 = 'ice_shelf_crack.xdmf'
    gmsh.write(path1)

    # Too display the mesh . . .
    #gmsh.fltk.run()

    gmsh.finalize()
    mesh_from_file = meshio.read(path1)
    triangle_mesh = meshio.read(path1)
    meshio.write(path2, meshio.Mesh(points=triangle_mesh.points[:,:2],cells={"triangle": triangle_mesh.cells_dict["triangle"]}))
    mesh = Mesh()
    with XDMFFile(path2) as infile:
            infile.read(mesh)
    return mesh





def make_variable_depth_cracks(bot,surf,length,ms,bot_crev_depth=0,surf_crev_depth=0.0,tol=1e-8,crack_spacing=10,crack_slope=0.0):
    """
    Create mesh with three cracks
    """
    gmsh.initialize()
    gmsh.model.add("TestModel")
    gmsh.option.setNumber("General.Terminal", 0)

    thick = surf-bot

    bot_crev_depth = np.minimum(bot_crev_depth,surf_crev_depth)-1.0

    ms_crack = np.minimum(thick/300,ms)
    #ms_crack = np.minimum(ms,ms)

    ms_crack = ms/2

    crack_pos=np.arange(0,length+crack_spacing,crack_spacing)+crack_spacing/2
    crack_pos = crack_pos[0:-1]
    id = 1

    # Start at 0
    
    gmsh.model.geo.addPoint(0, bot, 0, ms, id) 
    id = id+1

    bot_crev_depth_list = bot_crev_depth + crack_slope*crack_pos

    # Add bottom crevasses to domain
    for crack,bot_crev_depth in zip(crack_pos,bot_crev_depth_list):
         if crack>tol:
            gmsh.model.geo.addPoint(crack-tol, bot, 0, ms, id)
            id = id+1
         if crack<length:
            gmsh.model.geo.addPoint(crack, bot_crev_depth, 0, ms_crack, id)
         else:
            gmsh.model.geo.addPoint(length, bot, 0, ms_crack, id) 
         id = id+1
         if crack<length-tol:
            gmsh.model.geo.addPoint(crack+tol, bot, 0, ms, id)
            id +=1
    
    gmsh.model.geo.addPoint(length, bot, 0, ms, id)
    id+=1
    gmsh.model.geo.addPoint(length,surf,0,ms,id)
    id+=1

    # Add surface crevasses to domain
    for crack in crack_pos[::-1]:
         if crack<length-tol:
            gmsh.model.geo.addPoint(crack+tol, surf, 0, ms, id)
            id +=1
         if crack<length:
            gmsh.model.geo.addPoint(crack, surf_crev_depth, 0, ms_crack, id)
         else:
            gmsh.model.geo.addPoint(length, surf, 0, ms_crack, id) 
         id = id+1
         if crack>tol:
            gmsh.model.geo.addPoint(crack-tol, surf, 0, ms, id)
            id = id+1
            
        
    gmsh.model.geo.addPoint(0, surf, 0, ms, id) 
    id = id+1

     # Remove 1 id number because we added an extra one at the end
    id = id-1
    id_line = 1
    index = []
    for i in range(id-1):
         #if i<id+1:
         gmsh.model.geo.addLine(i+1, i+2, id_line)
         index.append(id_line)
         #else:
         #   gmsh.model.geo.addLine(i+1, 1, id_line)
         id_line +=1
    
    gmsh.model.geo.addLine(id, 1, id_line)
    index.append(id_line)
         
         
         
         


    # square (plate) curve loop
    gmsh.model.geo.addCurveLoop(index, 1)

    # square (plate) surface
    s = gmsh.model.geo.addPlaneSurface([1])



    # synchronize
    gmsh.model.geo.synchronize()

    # embed "crack" on plate
    #gmsh.model.mesh.embed(1, [l], 2, s)

    # generate mesh
    gmsh.model.mesh.generate(2)
    path1 = 'ice_shelf_crack.msh'
    path2 = 'ice_shelf_crack.xdmf'
    gmsh.write(path1)

    # Too display the mesh . . .
    #gmsh.fltk.run()

    gmsh.finalize()
    mesh_from_file = meshio.read(path1)
    triangle_mesh = meshio.read(path1)
    meshio.write(path2, meshio.Mesh(points=triangle_mesh.points[:,:2],cells={"triangle": triangle_mesh.cells_dict["triangle"]}))
    mesh = Mesh()
    with XDMFFile(path2) as infile:
            infile.read(mesh)
    return mesh



def make_variable_ice_thick_with_cracks(bot,surf,length,ms,bot_crev_depth=0,surf_crev_depth=0.0,tol=1e-8,crack_spacing=10,slope=0.0):
    """
    Create mesh with three cracks
    """
    gmsh.initialize()
    gmsh.model.add("TestModel")
    gmsh.option.setNumber("General.Terminal", 0)

    thick = surf-bot

    bot_crev_depth = np.minimum(bot_crev_depth,surf_crev_depth)-1.0

    ms_crack = np.minimum(thick/300,ms)
    #ms_crack = np.minimum(ms,ms)

    ms_crack = ms/2

    crack_pos=np.arange(0,length+crack_spacing,crack_spacing)+crack_spacing/2
    crack_pos = crack_pos[0:-1]
    id = 1

    # Start at 0
    
    gmsh.model.geo.addPoint(0, bot, 0, ms, id) 
    id = id+1

    bot_slope = 910/1020*slope 
    surf_slope = (1-910/1020)*slope



    frac = (bot_crev_depth-bot)/thick 


    
    
    # Add bottom crevasses to domain
    for crack in crack_pos:
         bot_crev_new = bot+bot_slope*crack + frac*((surf-surf_slope*crack) -(bot+bot_slope*crack)) + 0.01*crack
         if crack>tol:
            gmsh.model.geo.addPoint(crack-tol, bot+bot_slope*(crack-tol), 0, ms, id)
            id = id+1
         if crack<length:
            gmsh.model.geo.addPoint(crack, bot_crev_new, 0, ms_crack, id)
         else:
            gmsh.model.geo.addPoint(length, bot+bot_slope*length, 0, ms_crack, id) 
         id = id+1
         if crack<length-tol:
            gmsh.model.geo.addPoint(crack+tol, bot+bot_slope*(crack+tol), 0, ms, id)
            id +=1
    
    gmsh.model.geo.addPoint(length, bot+bot_slope*length, 0, ms, id)
    id+=1
    gmsh.model.geo.addPoint(length,surf-surf_slope*length,0,ms,id)
    id+=1

    # Add surface crevasses to domain
    for crack in crack_pos[::-1]:
         if crack<length-tol:
            gmsh.model.geo.addPoint(crack+tol, surf-surf_slope*(crack+tol), 0, ms, id)
            id +=1
         if crack<length:
            gmsh.model.geo.addPoint(crack, surf_crev_depth, 0, ms_crack, id)
         else:
            gmsh.model.geo.addPoint(length, surf-surf_slope*length, 0, ms_crack, id) 
         id = id+1
         if crack>tol:
            gmsh.model.geo.addPoint(crack-tol, surf-surf_slope*(crack-tol), 0, ms, id)
            id = id+1
            
        
    gmsh.model.geo.addPoint(0, surf, 0, ms, id) 
    id = id+1

     # Remove 1 id number because we added an extra one at the end
    id = id-1
    id_line = 1
    index = []
    for i in range(id-1):
         #if i<id+1:
         gmsh.model.geo.addLine(i+1, i+2, id_line)
         index.append(id_line)
         #else:
         #   gmsh.model.geo.addLine(i+1, 1, id_line)
         id_line +=1
    
    gmsh.model.geo.addLine(id, 1, id_line)
    index.append(id_line)
         
         
         
         


    # square (plate) curve loop
    gmsh.model.geo.addCurveLoop(index, 1)

    # square (plate) surface
    s = gmsh.model.geo.addPlaneSurface([1])



    # synchronize
    gmsh.model.geo.synchronize()

    # embed "crack" on plate
    #gmsh.model.mesh.embed(1, [l], 2, s)

    # generate mesh
    gmsh.model.mesh.generate(2)
    path1 = 'ice_shelf_crack.msh'
    path2 = 'ice_shelf_crack.xdmf'
    gmsh.write(path1)

    # Too display the mesh . . .
    #gmsh.fltk.run()

    gmsh.finalize()
    mesh_from_file = meshio.read(path1)
    triangle_mesh = meshio.read(path1)
    meshio.write(path2, meshio.Mesh(points=triangle_mesh.points[:,:2],cells={"triangle": triangle_mesh.cells_dict["triangle"]}))
    mesh = Mesh()
    with XDMFFile(path2) as infile:
            infile.read(mesh)
    return mesh
