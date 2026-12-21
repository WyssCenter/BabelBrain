'''
Tools to generate files for acoustic/viscoleastic simulations for TUS experiments

ABOUT:
     author        - Samuel Pichardo
     date          - June 23, 2021
     last update   - Sep 30, 2022

'''
import contextlib
import gc
import hashlib
import json
import zipfile
import os
import platform
import re
import subprocess
import sys
import tempfile
import threading
import time
from glob import glob
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel
import numpy as np
import numpy.linalg as npl
import pandas as pd
import pymeshfix
import trimesh
import yaml
from histoprint import print_hist, text_hist
from linetimer import CodeTimer
from nibabel import processing
from nibabel.affines import AffineError, to_matvec
from nibabel.imageclasses import spatial_axes_first
from nibabel.nifti1 import Nifti1Image
from scipy import ndimage
from scipy.spatial.transform import Rotation as R
from skimage.measure import label, regionprops
from trimesh import creation

# Artifact recording (see ArtifactIO.py); no-op unless BABEL_ARTIFACT_LOG is set.
try:
    from ArtifactIO import record as _rec_artifact
except Exception:
    def _rec_artifact(_p, **_k):
        return _p
try:
    import CTZTEProcessing
except:
    from . import CTZTEProcessing
try:
    from ConvMatTransform import (ReadTrajectoryBrainsight, itk_to_BSight,
                                  read_itk_affine_transform)
except:
    from .ConvMatTransform import (ReadTrajectoryBrainsight, itk_to_BSight,
                                   read_itk_affine_transform)
try:
    from FileManager import FileManager
except:
    from .FileManager import FileManager
from Utils.paths import resource_path

_IS_MAC = platform.system() == 'Darwin'


def smooth(inputModel, method='Laplace', iterations=30, laplaceRelaxationFactor=0.5, taubinPassBand=0.1, boundarySmoothing=True):
    """Smoothes surface model using a Laplacian filter or Taubin's non-shrinking algorithm.
    """
    import vtk
    if method == "Laplace":
      smoothing = vtk.vtkSmoothPolyDataFilter()
      smoothing.SetRelaxationFactor(laplaceRelaxationFactor)
    else:  # "Taubin"
      smoothing = vtk.vtkWindowedSincPolyDataFilter()
      smoothing.SetPassBand(taubinPassBand)
    smoothing.SetBoundarySmoothing(boundarySmoothing)
    smoothing.SetNumberOfIterations(iterations)
    smoothing.SetInputData(inputModel)
    smoothing.Update()
    
    return smoothing.GetOutput()

def MaskToStl(binmask,affine):
    import pyvista as pv
    import vtk
    pvvol=pv.wrap(binmask.astype(np.float32))
    surface=pvvol.contour(isosurfaces=np.array([0.9]))
    
    with tempfile.TemporaryDirectory() as tmpdirname:
        surface.save(tmpdirname+os.sep+'__t.vtk')

        reader = vtk.vtkPolyDataReader()
        reader.SetFileName(tmpdirname+os.sep+'__t.vtk')
        reader.ReadAllFieldsOn()
        reader.Update()

        writer = vtk.vtkSTLWriter()
        writer.SetInputData(smooth(reader.GetOutput()))
        writer.SetFileName(tmpdirname+os.sep+'__t.stl')
        writer.SetFileTypeToBinary()
        writer.Update()
        writer.Write()

        meshsurface=trimesh.load_mesh(tmpdirname+os.sep+'__t.stl')
        nP=(affine[:3,:3]@meshsurface.vertices.T).T
        nP[:,0]+=affine[0,3]
        nP[:,1]+=affine[1,3]
        nP[:,2]+=affine[2,3]
        meshsurface.vertices=nP

        os.remove(tmpdirname+os.sep+'__t.vtk')
        os.remove(tmpdirname+os.sep+'__t.stl')
    return meshsurface

MedianFilter=None
MedianCOMPUTING_BACKEND=''
def InitMedianGPUCallback(Callback=None,COMPUTING_BACKEND=2):
    global MedianFilter
    global MedianCOMPUTING_BACKEND
    MedianFilter = Callback
    if COMPUTING_BACKEND==1:
        MedianCOMPUTING_BACKEND='CUDA'
    elif COMPUTING_BACKEND==2:
        MedianCOMPUTING_BACKEND='OpenCL'
    elif COMPUTING_BACKEND==3:
        MedianCOMPUTING_BACKEND='Metal'
    else:
        MedianCOMPUTING_BACKEND='MLX'

VoxelizeFilter=None
VoxelizeCOMPUTING_BACKEND=''

def InitVoxelizeGPUCallback(Callback=None,COMPUTING_BACKEND=2):
    global VoxelizeFilter
    global VoxelizeCOMPUTING_BACKEND
    VoxelizeFilter = Callback
    if COMPUTING_BACKEND==1:
        VoxelizeCOMPUTING_BACKEND='CUDA'
    elif COMPUTING_BACKEND==2:
        VoxelizeCOMPUTING_BACKEND='OpenCL'
    elif COMPUTING_BACKEND==3:
        VoxelizeCOMPUTING_BACKEND='Metal'
    else:
        VoxelizeCOMPUTING_BACKEND='MLX'

MapFilter=None
MapFilterCOMPUTING_BACKEND=''
def InitMappingGPUCallback(Callback=None,COMPUTING_BACKEND=2):
    global MapFilter
    global MapFilterCOMPUTING_BACKEND
    MapFilter = Callback
    if COMPUTING_BACKEND==1:
        MapFilterCOMPUTING_BACKEND='CUDA'
    elif COMPUTING_BACKEND==2:
        MapFilterCOMPUTING_BACKEND='OpenCL'
    elif COMPUTING_BACKEND==3:
        MapFilterCOMPUTING_BACKEND='Metal'
    else:
        MapFilterCOMPUTING_BACKEND='MLX'

ResampleFilter=None
ResampleFilterCOMPUTING_BACKEND=''
def InitResampleGPUCallback(Callback=None,COMPUTING_BACKEND=2):
    global ResampleFilter
    global ResampleFilterCOMPUTING_BACKEND
    ResampleFilter = Callback
    if COMPUTING_BACKEND==1:
        ResampleFilterCOMPUTING_BACKEND='CUDA'
    elif COMPUTING_BACKEND==2:
        ResampleFilterCOMPUTING_BACKEND='OpenCL'
    elif COMPUTING_BACKEND==3:
        ResampleFilterCOMPUTING_BACKEND='Metal'
    else:
        ResampleFilterCOMPUTING_BACKEND='MLX'

BinaryClosingFilter=None
BinaryClosingFilterCOMPUTING_BACKEND=''
def InitBinaryClosingGPUCallback(Callback=None,COMPUTING_BACKEND=2):
    global BinaryClosingFilter
    global BinaryClosingFilterCOMPUTING_BACKEND
    BinaryClosingFilter = Callback
    if COMPUTING_BACKEND==1:
        BinaryClosingFilterCOMPUTING_BACKEND='CUDA'
    elif COMPUTING_BACKEND==2:
        BinaryClosingFilterCOMPUTING_BACKEND='OpenCL'
    elif COMPUTING_BACKEND==3:
        BinaryClosingFilterCOMPUTING_BACKEND='Metal'
    else:
        BinaryClosingFilterCOMPUTING_BACKEND='MLX'

LabelImage=None
LabelImageCOMPUTING_BACKEND=''
def InitLabelImageGPUCallback(Callback=None,COMPUTING_BACKEND=2):
    global LabelImage
    global LabelImageCOMPUTING_BACKEND
    LabelImage = Callback
    if COMPUTING_BACKEND==1:
        LabelImageCOMPUTING_BACKEND='CUDA'
    elif COMPUTING_BACKEND==2:
        LabelImageCOMPUTING_BACKEND='OpenCL'
    elif COMPUTING_BACKEND==3:
        LabelImageCOMPUTING_BACKEND='Metal'
    else:
        LabelImageCOMPUTING_BACKEND='MLX'

def ConvertMNItoSubjectSpace(M1_C,DataPath,T1Conformal_nii,bUseFlirt=True,PathSimnNIBS=''):
    '''
    Convert MNI coordinates to patient coordinates using SimbNIBS converted data
    
    M1_C is a [3] list or array of 3 MNI coordinates
    DataPath is the path to the main subject data directory where the XXXX_T1fs_conform.nii.gz SimbNIBS T1W output file is located
    T1Conformal_nii is the name of SimbNIBS T1W output file, such as SimbNIBS_LIFU_01_T1fs_conform.nii.gz
    
    bUseFlirt (default True) indicates if using FSL flirt as the tool to convert from MNI to subject coordinates, otherwise use 
    PathSimnNIBS path to mni2subject_coords SimnNIBS tool

    ABOUT:
         author        - Samuel Pichardo
         date          - Nov 27, 2021
         last update   - Nov 27, 2021
    
    '''
    if bUseFlirt:
        M1_MNI = '%f %f %f' % (M1_C[0],M1_C[1],M1_C[2])
        with open(DataPath+'mni.csv','w') as f:
            f.write(M1_MNI)
        rcmd=['$FSLDIR/bin/flirt','-in','T1Conformal_nii', '-ref', '$FSLDIR/data/standard/MNI152_T1_1mm', '-omat',
              DataPath+'anat2mni.xfm','-out','DataPath','anat_norm']
        print(rcmd)
        result = subprocess.run(rcmd,capture_output=True, text=True)
        print("stdout:", result.stdout)
        print("stderr:", result.stderr)
        if result.returncode !=0:
            raise SystemError("Something didn't work when trying to run flirt")

        rcmd =['$FSLDIR/bin/std2imgcoord', '-img',T1Conformal_nii,'-std','$FSLDIR/data/standard/MNI152_T1_1mm.nii',
               '-xfm',DataPath+'anat2mni.xfm', DataPath+'mni.csv']

        with open(DataPath+"natspace.tsv", 'w') as f:
            result=subprocess.run(rcmd, stdout=f,text=True)

        if result.returncode !=0:
            raise ValueError("Something didn't work when trying to convert from MNI to subject, check all paths are correct")

        with open(DataPath+'natspace.tsv','r') as f:
            subjectcoordinates=f.readlines()
        subjectcoordinates=np.asarray(subjectcoordinates[0].split('  ')).astype(float)

    else:
        M1_MNI = 'Generic,%f,%f,%f,M1'
        with open(DataPath+'mni.csv','w') as f:
            f.write(M1_MNI)
        rcmd = [PathSimnNIBS+"mni2subject_coords",'-m',DataPath+'m2m_SimbNIBS_LIFU_02/', '-s',
                DataPath+'mni.csv','-o',DataPath+'subject.csv']

        print(rcmd)
        result=subprocess.run(rcmd,capture_output=True, text=True)
        if result.returncode !=0:
            raise ValueError("Something didn't work when trying to convert from MNI to subject, check all paths are correct")
        with open(DataPath+'subject.csv','r') as f:
            subjectcoordinates=f.readlines()
        subjectcoordinates=np.asarray(subjectcoordinates[0].split(',')[1:4]).astype(float)
    print('MNI coordinates',M1_C)
    print('patient coordinates',subjectcoordinates)
    return subjectcoordinates

_CudaAffineKernel=None

def _CudaPointIndices(cp,Points,InvAffine,ChunkSize=1<<23):
    global _CudaAffineKernel
    if _CudaAffineKernel is None:
        _CudaAffineKernel=cp.ElementwiseKernel(
            'float32 x, float32 y, float32 z, raw float32 A',
            'int64 ri, int64 rj, int64 rk',
            '''
            ri = (long long)rintf(__fmaf_rn(A[3], 1.0f, __fmaf_rn(A[2], z, __fmaf_rn(A[1], y, __fmul_rn(A[0], x)))));
            rj = (long long)rintf(__fmaf_rn(A[7], 1.0f, __fmaf_rn(A[6], z, __fmaf_rn(A[5], y, __fmul_rn(A[4], x)))));
            rk = (long long)rintf(__fmaf_rn(A[11], 1.0f, __fmaf_rn(A[10], z, __fmaf_rn(A[9], y, __fmul_rn(A[8], x)))));
            ''',
            'babel_affine_ijk')
    InvAffineGPU=cp.asarray(np.ascontiguousarray(InvAffine[:3,:],dtype=np.float32))
    nPoints=Points.shape[0]
    for nStart in range(0,nPoints,ChunkSize):
        XYZ=cp.asarray(Points[nStart:nStart+ChunkSize])
        yield _CudaAffineKernel(XYZ[:,0],XYZ[:,1],XYZ[:,2],InvAffineGPU)

def _CudaMarkPoints(cp,MaskGPU,Points,InvAffine):
    for I,J,K in _CudaPointIndices(cp,Points,InvAffine):
        inds=(I<MaskGPU.shape[0])&(J<MaskGPU.shape[1])&(K<MaskGPU.shape[2])
        I=I[inds]
        J=J[inds]
        K=K[inds]
        if bool(((I<-MaskGPU.shape[0])|(J<-MaskGPU.shape[1])|(K<-MaskGPU.shape[2])).any()):
            raise IndexError('point index out of bounds for mask of shape '+str(MaskGPU.shape))
        MaskGPU[I,J,K]=1

def _BinaryErosion(Mask,iterations):
    if VoxelizeFilter is not None and VoxelizeCOMPUTING_BACKEND=='CUDA':
        import cupy as cp
        from cupyx.scipy import ndimage as cndimage
        Device=getattr(VoxelizeFilter,'__globals__',{}).get('ctx')
        if not isinstance(Device,cp.cuda.Device):
            Device=None
        with (Device if Device is not None else contextlib.nullcontext()):
            try:
                return cndimage.binary_erosion(cp.asarray(Mask),iterations=iterations,brute_force=True).get()
            except Exception as e:
                print('GPU erosion failed, using CPU erosion instead:',e)
            finally:
                cp.get_default_memory_pool().free_all_blocks()
    return ndimage.binary_erosion(Mask,iterations=iterations)

def _BinaryDilation(Mask,iterations):
    if VoxelizeFilter is not None and VoxelizeCOMPUTING_BACKEND=='CUDA':
        import cupy as cp
        from cupyx.scipy import ndimage as cndimage
        Device=getattr(VoxelizeFilter,'__globals__',{}).get('ctx')
        if not isinstance(Device,cp.cuda.Device):
            Device=None
        with (Device if Device is not None else contextlib.nullcontext()):
            try:
                return cndimage.binary_dilation(cp.asarray(Mask),iterations=iterations,brute_force=True).get()
            except Exception as e:
                print('GPU dilation failed, using CPU dilation instead:',e)
            finally:
                cp.get_default_memory_pool().free_all_blocks()
    return ndimage.binary_dilation(Mask,iterations=iterations)

def _CudaMasksFromPoints(skin_grid,skull_grid,csf_grid,InVAffineRot,baseaffineRot,Location,Device=None):
    import cupy as cp
    if not isinstance(Device,cp.cuda.Device):
        Device=None
    with (Device if Device is not None else contextlib.nullcontext()):
        try:
            return _CudaMasksOnDevice(cp,skin_grid,skull_grid,csf_grid,InVAffineRot,baseaffineRot.copy(),Location)
        except cp.cuda.memory.OutOfMemoryError as e:
            print('GPU masking ran out of memory, using CPU masking instead:',e)
            return None
        finally:
            cp.get_default_memory_pool().free_all_blocks()

def _CudaMasksOnDevice(cp,skin_grid,skull_grid,csf_grid,InVAffineRot,baseaffineRot,Location):
    AffMin=None
    for I,J,K in _CudaPointIndices(cp,skin_grid,InVAffineRot):
        ChunkMin=np.array([int(I.min()),int(J.min()),int(K.min())])
        AffMin=ChunkMin if AffMin is None else np.minimum(AffMin,ChunkMin)
    NewOrig=baseaffineRot @np.array([AffMin[0],AffMin[1],AffMin[2],1]).reshape((4,1))
    baseaffineRot[:,3]=NewOrig.flatten()
    InVAffineRot=np.linalg.inv(baseaffineRot)
    InVAffineRot=InVAffineRot.astype(skin_grid.dtype)
    ALoc=np.ones((4,1),dtype=skin_grid.dtype)
    ALoc[:3,0]=np.array(Location,dtype=skin_grid.dtype)
    LocFocalPoint=np.array([int(v[0]) for v in next(_CudaPointIndices(cp,ALoc[:3,:].T.copy(),InVAffineRot))],np.int64)
    AffMax=LocFocalPoint.copy()
    for I,J,K in _CudaPointIndices(cp,skin_grid,InVAffineRot):
        AffMax=np.maximum(AffMax,np.array([int(I.max()),int(J.max()),int(K.max())]))
    SkinGPU=cp.zeros(tuple(AffMax+1),cp.int8)
    for I,J,K in _CudaPointIndices(cp,skin_grid,InVAffineRot):
        SkinGPU[I,J,K]=1
    SkinGPU[int(LocFocalPoint[0]),int(LocFocalPoint[1]),int(LocFocalPoint[2])]=1
    BinMaskConformalSkinRot=SkinGPU.get()
    del SkinGPU
    MaskGPU=cp.zeros(BinMaskConformalSkinRot.shape,cp.int8)
    _CudaMarkPoints(cp,MaskGPU,skull_grid,InVAffineRot)
    BinMaskConformalSkullRot=MaskGPU.get()
    MaskGPU=cp.zeros(BinMaskConformalSkinRot.shape,cp.uint8)
    _CudaMarkPoints(cp,MaskGPU,csf_grid,InVAffineRot)
    BinMaskConformalCSFRot=MaskGPU.get()
    del MaskGPU
    return BinMaskConformalSkinRot,BinMaskConformalSkullRot,BinMaskConformalCSFRot,LocFocalPoint,InVAffineRot,baseaffineRot

def DoIntersect(Mesh1,Mesh2,bForceUseBlender=False):
    # Fix broken meshes
    if Mesh1.body_count != 1:
        print('Mesh 1 is invalid... trying to fix')
        Mesh1 = FixMesh(Mesh1)
    if Mesh2.body_count != 1:
        print('Mesh 2 is invalid... trying to fix')
        Mesh2 = FixMesh(Mesh2)

    for mesh in [Mesh1,Mesh2]:
        if not mesh.is_volume:
            print("Mesh still broken, one last try to fix it")
            mesh.update_faces(mesh.unique_faces())
            mesh.update_faces(mesh.nondegenerate_faces())
            mesh.remove_unreferenced_vertices()
            mesh.merge_vertices()
            mesh.fix_normals()
            trimesh.repair.fill_holes(mesh) 
    
    # Perform intersection
    engine = 'blender' if bForceUseBlender else 'manifold'
    print(f"Performing intersection with {engine}")
    try:
        Mesh1_intersect = trimesh.boolean.intersection((Mesh1, Mesh2), engine=engine)
    except:
        print("Intersection failed, trying again without check_volume")
        Mesh1_intersect = trimesh.boolean.intersection((Mesh1, Mesh2), engine=engine, check_volume=False)

    # Check intersection is valid
    if Mesh1_intersect.is_empty:
        raise ValueError("Trajectory is outside headspace")    
    
    return Mesh1_intersect

def FixMesh(inmesh):
    with tempfile.TemporaryDirectory() as tmpdirname:
        inmesh.export(tmpdirname+os.sep+'__in.stl')
        pymeshfix.clean_from_file(tmpdirname+os.sep+'__in.stl', tmpdirname+os.sep+'__out.stl')
        fixmesh=trimesh.load_mesh(tmpdirname+os.sep+'__out.stl')
        os.remove(tmpdirname+os.sep+'__in.stl')
        os.remove(tmpdirname+os.sep+'__out.stl')
    return fixmesh

def RunMeshConv(reference,mesh,finalname,SimbNINBSRoot=''):
    scriptbase = os.path.join(resource_path(__file__), "ExternalBin", "SimbNIBSMesh")
    if sys.platform == 'linux' or _IS_MAC:
        if sys.platform == 'linux':
            shell='bash'
            path_script = os.path.join(resource_path(__file__), "ExternalBin/SimbNIBSMesh/run_linux.sh")
        elif _IS_MAC:
            shell='zsh'
            path_script = os.path.join(resource_path(__file__), "ExternalBin/SimbNIBSMesh/run_mac.sh")
        
        print("Starting MeshConv")
        result = subprocess.run(
                [shell,
                path_script,
                SimbNINBSRoot,
                scriptbase,
                reference,
                mesh,
                finalname], capture_output=True, text=True
        )
        print("stdout:", result.stdout)
        print("stderr:", result.stderr)
        result=result.returncode 
    else:
        path_script = os.path.join(resource_path(__file__), "ExternalBin", "SimbNIBSMesh", "run_win.bat")
        print('path_script for MeshConv',path_script)
        print("Starting MeshConv")
        result = subprocess.run(
                [path_script,
                SimbNINBSRoot,
                scriptbase,
                reference,
                mesh,
                finalname], capture_output=True, text=True,shell=True,
        )
        print("stdout:", result.stdout)
        print("stderr:", result.stderr)
        result=result.returncode 
    print("MeshConv Finished")

def FlippedAffine(shape,affine,bFlipINifti,bFlipJNifti):
    if bFlipINifti:
        F = np.array([
            [-1,  0, 0, shape[0] - 1],
                [0,  1, 0, 0],
                [0,  0, 1, 0],
                [0,  0, 0, 1],
        ])
        affine = affine @ F
    if bFlipJNifti:
        F = np.array([
            [1,  0, 0, 0],
            [0, -1, 0, shape[1] - 1],
            [0,  0, 1, 0],
            [0,  0, 0, 1],
        ])
        affine = affine @ F
    return affine

def ApplyFlipping(data,affine,bFlipINifti,bFlipJNifti):
    if bFlipINifti:
        print('Flipping I Direction of raw matrix in Nifti file')
        N_I = data.shape[0]
        data = np.ascontiguousarray(data[::-1,:, :])
        F = np.array([
            [-1,  0, 0, N_I - 1],
                [0,  1, 0, 0],
                [0,  0, 1, 0],
                [0,  0, 0, 1],
        ])
        affine = affine @ F
    if bFlipJNifti:
        print('Flipping J Direction of raw matrix in Nifti file')
        N_J = data.shape[1]
        data = np.ascontiguousarray(data[:, ::-1, :])
        F = np.array([
            [1,  0, 0, 0],
            [0, -1, 0, N_J - 1],
            [0,  0, 1, 0],
            [0,  0, 0, 1],
        ])
        affine = affine @ F
    return data,affine
    
        
#process first with SimbNIBS
def _FileDigest(fname):
    h=hashlib.sha256()
    with open(fname,'rb') as f:
        for chunk in iter(lambda: f.read(1<<20),b''):
            h.update(chunk)
    return h.hexdigest()

_SURFACE_KEY_VERSION='surfaces-v2'

def _SurfaceMarker(charminput):
    return os.path.join(os.path.dirname(charminput),'final_tissues_babelbrain_surfaces.txt')

def _ExactMeshName(stl):
    return os.path.splitext(stl)[0]+'_babelbrain_mesh.npz'

def _SurfaceFiles(stls):
    return list(stls)+[_ExactMeshName(f) for f in stls]

def _SurfaceKey(charminput,stls):
    return '\n'.join([_SURFACE_KEY_VERSION]+[_FileDigest(f) for f in [charminput]+_SurfaceFiles(stls)])

def _SurfacesReusable(charminput,stls,marker):
    try:
        if not all(os.path.isfile(f) for f in [marker]+_SurfaceFiles(stls)):
            return False
        with open(marker) as f:
            return f.read()==_SurfaceKey(charminput,stls)
    except OSError:
        return False

def _LoadExactSurfaces(file_manager,stls):
    try:
        meshes={}
        for f in stls:
            with np.load(_ExactMeshName(f)) as d:
                meshes[f]=trimesh.Trimesh(vertices=d['vertices'],faces=d['faces'],process=False)
    except (OSError,ValueError,KeyError,zipfile.BadZipFile) as e:
        print('Could not load exact surfaces',e)
        return False
    file_manager.saved_objects.update(meshes)
    return True

def _SaveExactMesh(mesh,fname):
    tmp='%s.%d.tmp' % (fname,os.getpid())
    try:
        with open(tmp,'wb') as g:
            np.savez(g,vertices=np.asarray(mesh.vertices),faces=np.asarray(mesh.faces))
        os.replace(tmp,fname)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)

def _WriteSurfaceMarker(file_manager,charminput,stls,meshes,marker):
    try:
        for f,m in zip(stls,meshes):
            file_manager.wait_for_file(f)
            if f in file_manager.failed_saves or os.path.getsize(f)!=84+50*len(m.faces):
                print('Surface file incomplete, not marking for reuse',f)
                return
            _SaveExactMesh(m,_ExactMeshName(f))
        with open(marker,'w') as f:
            f.write(_SurfaceKey(charminput,stls))
    except OSError as e:
        print('Could not write surface reuse marker',e)

_COREG_KEY_VERSION='coreg-v1'

def _CoregCacheFiles(file_manager,CTType):
    of=file_manager.output_files
    if CTType in [2,3]:
        return [of['T1fnameBiasCorrec'],of['ZTEfnameBiasCorrec'],of['ZTEInT1W']]
    if file_manager.coreg==1:
        return [of['T1fnameBiasCorrec'],of['T1fname_CTRes'],of['CTInT1W']]
    return []

def _CoregMarker(file_manager,CTType):
    if not _CoregCacheFiles(file_manager,CTType):
        return None
    main=file_manager.output_files['ZTEInT1W' if CTType in [2,3] else 'CTInT1W']
    return re.sub(r'\.nii(\.gz)?$','',main)+'_babelbrain_coreg.json'

def _CoregPrecursors(file_manager):
    of=file_manager.output_files
    return [of['ReuseSimbNIBS'],of['Skull_STL'],of['CSF_STL'],of['Skin_STL']]

def _CoregParams(CTType,ElastixOptimizer,bInvertZTE,ResampleBackend):
    params={'ElastixOptimizer':ElastixOptimizer}
    if CTType==2:
        params['bInvertZTE']=bool(bInvertZTE)
    if CTType not in [2,3]:
        params['Resample']=None if ResampleBackend is None else str(ResampleBackend)
    return params

def _CoregKey(file_manager,T1Conformal_nii,CTType,params):
    inputs=[T1Conformal_nii,file_manager.input_files['ExtraScan'],file_manager.input_files['SimbNIBSinput']]
    key={'version':_COREG_KEY_VERSION,
         'CTType':int(CTType),
         'coreg':None if CTType in [2,3] or file_manager.coreg is None else int(file_manager.coreg),
         'params':params,
         'precursors':file_manager.generate_checksum(_CoregPrecursors(file_manager)).decode('utf-8'),
         'inputs':[_FileDigest(f) for f in inputs]}
    return json.loads(json.dumps(key))

def _CoregHeaderMatches(fname,key):
    descrip=key['precursors'].encode('utf-8')
    if len(descrip)>80:
        return True
    return bytes(nibabel.load(fname).header['descrip'].tobytes()).rstrip(b'\x00')==descrip

def _CachedCoreg(file_manager,T1Conformal_nii,CTType,params,marker):
    files=_CoregCacheFiles(file_manager,CTType)
    try:
        if marker is None or not all(os.path.isfile(f) for f in [marker]+files):
            return None
        with open(marker) as f:
            entry=json.load(f)
        key=_CoregKey(file_manager,T1Conformal_nii,CTType,params)
        if entry.get('key')!=key or entry.get('files')!=[_FileDigest(f) for f in files]:
            return None
        if not _CoregHeaderMatches(files[0],key):
            return None
        return entry
    except (OSError,RuntimeError,ValueError,KeyError,TypeError) as e:
        print('Coregistration reuse check failed',e)
        return None

def _RemoveCoregMarker(marker):
    if marker is None:
        return
    try:
        os.remove(marker)
    except FileNotFoundError:
        pass
    except OSError as e:
        print('Could not remove previous coregistration marker',marker,e)

def _WriteCoregMarker(file_manager,T1Conformal_nii,CTType,params,marker,affine):
    try:
        files=_CoregCacheFiles(file_manager,CTType)
        for f in files:
            file_manager.wait_for_file(f)
        if any(f in file_manager.failed_saves for f in files) or not all(os.path.isfile(f) for f in files):
            print('Coregistration files incomplete, not marking for reuse')
            return
        key=_CoregKey(file_manager,T1Conformal_nii,CTType,params)
        if not _CoregHeaderMatches(files[0],key):
            print('Coregistration files do not match their inputs, not marking for reuse')
            return
        entry={'key':key,'files':[_FileDigest(f) for f in files],'affine':affine}
        tmp='%s.%d.tmp' % (marker,os.getpid())
        try:
            with open(tmp,'w') as f:
                json.dump(entry,f)
            os.replace(tmp,marker)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    except (OSError,RuntimeError,ValueError,KeyError,TypeError) as e:
        print('Could not write coregistration reuse marker',e)

def _StartCoregMarker(file_manager,T1Conformal_nii,CTType,params,marker,affine=None):
    t=threading.Thread(target=_WriteCoregMarker,
                       args=(file_manager,T1Conformal_nii,CTType,params,marker,affine),
                       name='babelbrain-coreg-marker',
                       daemon=False)
    t.start()
    return t

def _RunCoregCached(file_manager,T1Conformal_nii,CTType,params,bForceFullRecalculation,compute):
    marker=_CoregMarker(file_manager,CTType)
    if marker is None:
        return compute(),None
    if not bForceFullRecalculation:
        with CodeTimer("CTS:L3:S1: Checking if coregistration can be reused",unit='s'):
            entry=_CachedCoreg(file_manager,T1Conformal_nii,CTType,params,marker)
        if entry is not None:
            print('Reusing bias correction and coregistration, inputs unchanged')
            return None,entry
    _RemoveCoregMarker(marker)
    result=compute()
    affine=None
    if CTType in [2,3]:
        affine=file_manager.saved_objects[file_manager.output_files['ZTEInT1W']].affine.tolist()
    _StartCoregMarker(file_manager,T1Conformal_nii,CTType,params,marker,affine)
    return result,None

def _ReuseZTECoreg(file_manager,entry):
    rT1=file_manager.output_files['T1fnameBiasCorrec']
    rZTE=file_manager.output_files['ZTEInT1W']
    cached=file_manager.load_file(rZTE)
    file_manager.saved_objects[rZTE]=nibabel.Nifti1Image(cached.get_fdata(dtype=np.float32),
                                                         np.array(entry['affine'],dtype=np.float64))
    return rT1,rZTE

def GetSkullMaskFromSimbNIBSSTL(SimbNIBSDir='4007/4007_keep/m2m_4007_keep/',
                                SimbNIBSType='charm',# indicate if processing was done with charm or headreco
                                T1Source_nii ='4007/4007_keep/m2m_4007_keep/T1.nii.gz',
                                T1Conformal_nii='4007/4007_keep/m2m_4007_keep/T1fs_conform.nii.gz', #be sure it is the conformal 
                                CT_or_ZTE_input=None,
                                CTType = 0,
                                CoregCT_MRI=0, #if using CT, 0 does not coreg (assuming this was done previously), 1 from CT to MRI
                                ZTERange=(0.1,0.6),
                                HUThreshold=300.0,
                                HUCapThreshold=2100.0,
                                CT_quantification=10, #bits
                                Mat4Trajectory=None, #path to file containing trajectory information or 4x4 ndarray
                                TrajectoryType='brainsight', #only used if Mat4Trajectory is a path                     
                                Foc=135.0, #Tx focal length
                                TxDiam=157.0, # Tx aperture diameter used for FOV subvolume
                                Location=[27.5, -42, 42],#RAS location of target ,
                                TrabecularProportion=0.8, #proportion of trabecular bone
                                SpatialStep=1500/500e3/9*1e3, #step of mask to reconstruct , mm
                                prefix='', #Id to add to output file for identification
                                bPlot=True,
                                bForceFullRecalculation=False,
                                bForceUseBlender=False, # we use manifol3d by default, but we let open to use blender as backup
                                factorEnlargeRadius=1.05,
                                bApplyBOXFOV=False,
                                FOVDiameter=60.0, # diameter for  manual FOV
                                FOVLength=300.0, # lenght FOV
                                ElastixOptimizer='AdaptiveStochasticGradientDescent',
                                bDisableCTMedianFilter=False,
                                PetraMRIPeakDistance=50,
                                PetraNPeaks=2,
                                bInvertZTE=False,
                                bGeneratePETRAHistogram=False,
                                bSegmentBrainTissue=False,
                                SimbNINBSRoot='',
                                PETRASlope=-2080.0,
                                PETRAOffset=2133.2,
                                ZTESlope=-2085.0,
                                ZTEOffset=2329.0,
                                DensityThreshold=1200.0, #this is in case the input data is rather a density map
                                DeviceName='',
                                bMaximizeBoneRim=False,
                                bSaveCTMaximized=False,
                                bExtractAirRegions=True,
                                TrajectoryNumber=0,
                                RegionAirCT=[-1200,-400],
                                bFlipINifti=False,
                                bFlipJNifti=False): #created reduced FOV
    '''
    Generate masks for acoustic/viscoelastic simulations. 
    It creates an Nifti file that is in subject space using as main inputs the output files of the headreco tool and location of coordinates where focal point is desired
    
    
    ABOUT:
         author        - Samuel Pichardo
         date          - June 23, 2021
         last update   - Nov 27, 2021
    
    '''
    print('Starting Masking Process')
    
    if CTType==4:
        TypeThresold=DensityThreshold
    else:
        TypeThresold=HUThreshold

    # Create file manager for step 1
    S1_file_manager = FileManager(simNIBS_dir = SimbNIBSDir,
                                    simbNIBS_type = SimbNIBSType,
                                    T1_fname = T1Source_nii,
                                    T1_iso_fname = T1Conformal_nii,
                                    extra_scan_fname = CT_or_ZTE_input,
                                    prefix = prefix,
                                    current_CT_type = CTType,
                                    coreg = CoregCT_MRI,
                                    current_HUT = TypeThresold,
                                    current_pCT_range = ZTERange)

    inputfilenames = S1_file_manager.input_files
    outputfilenames = S1_file_manager.output_files

    if bSegmentBrainTissue:
        mshfile = glob(os.path.join(SimbNIBSDir,'*.msh'))
        if len(mshfile)!=1:
            raise RuntimeError("There should be one (and only one) .msh file at " + SimbNIBSDir)
        mshfile=mshfile[0]

    #load T1W
    T1Conformal = S1_file_manager.load_file(T1Conformal_nii)
    baseaffine=T1Conformal.affine.copy()
    print('baseaffine',baseaffine,"\n")
    #sanity test to verify we have an isotropic scan
    assert(np.allclose(np.array(T1Conformal.header.get_zooms()),np.ones(3),rtol=1e-3))
    
    baseaffine[0,0]*=SpatialStep
    baseaffine[1,1]*=SpatialStep
    baseaffine[2,2]*=SpatialStep

    skull_stl=outputfilenames['Skull_STL']
    csf_stl=outputfilenames['CSF_STL']
    skin_stl=outputfilenames['Skin_STL']
    
    if bForceFullRecalculation==False:
        with CodeTimer("CTS:L3:S1: Checking if previously generated files can be reused", unit="s"):
            bReuseFiles, prevoutputfilenames = S1_file_manager.check_reuse_files(inputfilenames,outputfilenames)
    else:
        bReuseFiles=False
    print(f"bReuseFiles, bForceFullRecalculation: {bReuseFiles,bForceFullRecalculation}")

    if SimbNIBSType=='charm':
        if bReuseFiles:
            tissues = S1_file_manager.load_file(inputfilenames['SimbNIBSinput'])
            tissues = S1_file_manager.nibabel_to_sitk(tissues)
            TMaskItk = tissues > 0
            reuse_stls=[skin_stl,csf_stl,skull_stl]
            if not (_SurfacesReusable(inputfilenames['SimbNIBSinput'],reuse_stls,_SurfaceMarker(inputfilenames['SimbNIBSinput'])) and
                    _LoadExactSurfaces(S1_file_manager,reuse_stls)):
                print('Exact surfaces not available, using STL files')
        else:
            #while charm is much more powerful to segment skull regions, we need to calculate the meshes ourselves
            charminput = inputfilenames['SimbNIBSinput']
            charm = S1_file_manager.load_file(charminput)
            charmdata=np.ascontiguousarray(charm.get_fdata(dtype=np.float32))[:,:,:,0]
            AllTissueRegion=charmdata>0 #this mimics what the old headreco does for skin
            
            tissues = S1_file_manager.load_file(charminput)
            tissues = S1_file_manager.nibabel_to_sitk(tissues)
            TMaskItk = tissues > 0

            BoneRegion=(charmdata>0) & (charmdata!=5) #this mimics what the old headreco does for bone
            CSFRegion=(charmdata==1) | (charmdata==2) | (charmdata==3) | (charmdata==9) #this mimics what the old headreco does for skin
            surface_stls=[skin_stl,csf_stl,skull_stl]
            surface_marker=_SurfaceMarker(charminput)
            if not bForceFullRecalculation and _SurfacesReusable(charminput,surface_stls,surface_marker) and \
                    _LoadExactSurfaces(S1_file_manager,surface_stls):
                print('Reusing skin, csf and bone surfaces, segmentation unchanged')
            else:
                bSurfaceFilesCleared=True
                for f in [surface_marker]+_SurfaceFiles(surface_stls):
                    try:
                        os.remove(f)
                    except FileNotFoundError:
                        pass
                    except OSError as e:
                        print('Could not remove previous surface file',f,e)
                        bSurfaceFilesCleared=False
                with CodeTimer("CTS:L3:S1: charm surface recon",unit='s'), tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as fixdirname:
                    from Utils.mesh_fix import FinishMeshFix, StartMeshFix, StopMeshFixes
                    fix_jobs={}
                    try:
                        skin_mesh=MaskToStl(AllTissueRegion,charm.affine)
                        if skin_mesh.body_count != 1:
                            print('skin_mesh is invalid... trying to fix')
                            fix_jobs['skin']=StartMeshFix(skin_mesh,fixdirname,'skin')
                        csf_mesh=MaskToStl(CSFRegion,charm.affine)
                        if csf_mesh.body_count != 1:
                            print('csf_mesh is invalid... trying to fix')
                            fix_jobs['csf']=StartMeshFix(csf_mesh,fixdirname,'csf')
                        skull_mesh=MaskToStl(BoneRegion,charm.affine)
                        if skull_mesh.body_count != 1:
                            print('skull_mesh is invalid... trying to fix')
                            fix_jobs['skull']=StartMeshFix(skull_mesh,fixdirname,'skull')

                        if 'skin' in fix_jobs:
                            skin_mesh = FinishMeshFix(fix_jobs['skin'],skin_mesh,FixMesh)
                        S1_file_manager.save_file(file_data=skin_mesh,filename=skin_stl)

                        if 'csf' in fix_jobs:
                            csf_mesh = FinishMeshFix(fix_jobs['csf'],csf_mesh,FixMesh)
                        S1_file_manager.save_file(file_data=csf_mesh,filename=csf_stl)

                        if 'skull' in fix_jobs:
                            skull_mesh = FinishMeshFix(fix_jobs['skull'],skull_mesh,FixMesh)
                        S1_file_manager.save_file(file_data=skull_mesh,filename=skull_stl)
                    finally:
                        StopMeshFixes(fix_jobs.values())
                if bSurfaceFilesCleared:
                    threading.Thread(target=_WriteSurfaceMarker,
                                     args=(S1_file_manager,charminput,surface_stls,
                                           [m.copy() for m in (skin_mesh,csf_mesh,skull_mesh)],surface_marker),
                                     daemon=False).start()

            S1_file_manager.save_file(file_data=None,filename=outputfilenames['ReuseSimbNIBS'],precursor_files=inputfilenames.values())
            gc.collect()
    else:
        tissues = S1_file_manager.load_file(inputfilenames['SimbNIBSinput'])
        tissues = S1_file_manager.nibabel_to_sitk(tissues)
        TMaskItk = tissues > 0
        S1_file_manager.save_file(file_data=None,filename=outputfilenames['ReuseSimbNIBS'],precursor_files=inputfilenames.values())

    #building a cone object representing acoustic beam pointing to desired location
    RadCone=TxDiam/2*factorEnlargeRadius
    if type(Foc) is tuple:
        Foc=Foc[0]
    HeightCone=np.sqrt(Foc**2-RadCone**2)
    print('HeightCone',HeightCone)
    
    InVAffine=np.linalg.inv(baseaffine)

    if type(Mat4Trajectory) is np.ndarray:
        print('Mat4Trajectory passed as an array')
        RMat=Mat4Trajectory.copy()
        if len(RMat.shape)==3: #multi trajectory
            RMat=RMat[:,:,TrajectoryNumber]
    else:
        if TrajectoryType =='brainsight':
            print('*'*40+'\n Reading orientation and target location directly from Brainsight export\n'+'*'*40)
            RMat=ReadTrajectoryBrainsight(Mat4Trajectory)
            if len(RMat.shape)==3: #multi trajectory
                RMat=RMat[:,:,TrajectoryNumber]
        elif TrajectoryType =='slicer':
            inMat=read_itk_affine_transform(Mat4Trajectory)
            if len(inMat.shape)==3: #multi trajectory
                inMat=inMat[:,:,TrajectoryNumber]
            #we add this as in Brainsight the needle for trajectory starts at with a vector pointing 
            #to the feet direction , while in SlicerIGT it starts with a vector towards the head
            print('*'*40+'\n Reading orientation and target location directly from Slicer export\n'+'*'*40)
            RMat = itk_to_BSight(inMat)
        else:
            raise ValueError("Trajectory type not supported yet: "+TrajectoryType)

    print('Trajectory Matrix\n',RMat)
    Location=RMat[:3,3].tolist()
    print('Location',Location)
    #Ok maybe a bit too lacking of simplification..... 
    TransformationCone=np.eye(4)
    TransformationCone[2,2]=-1
    OrientVec=np.array([0,0,1]).reshape((1,3))
    TransformationCone[0,3]=Location[0]
    TransformationCone[1,3]=Location[1]
    TransformationCone[2,3]=Location[2]+HeightCone
    Cone=creation.cone(RadCone,HeightCone)
    Cone.apply_transform(TransformationCone.copy())

    TransformationCone[2,3]=Location[2]
   
    TransformationCone=np.eye(4)
    TransformationCone[0,3]=-Location[0]
    TransformationCone[1,3]=-Location[1]
    TransformationCone[2,3]=-Location[2]

    Cone.apply_transform(TransformationCone)
    
    RMat=RMat[:3,:3]
    
    TransformationCone=np.eye(4)
    TransformationCone[0,3]=Location[0]
    TransformationCone[1,3]=Location[1]
    TransformationCone[2,3]=Location[2]
    
    TransformationCone[0:3,0:3]=RMat

    Cone.apply_transform(TransformationCone)

    CumulativeTransform=TransformationCone.copy()

    print('Final RMAT')
    print(RMat)
    
    skin_mesh_full = S1_file_manager.load_file(skin_stl)
    #we intersect the skin region with a cone region oriented in the same direction as the acoustic beam
    skin_mesh =DoIntersect(skin_mesh_full.copy(),Cone,bForceUseBlender=bForceUseBlender)

    #we obtain the list of Cartesian voxels inside the skin region intersected by the cone    
    with CodeTimer("CTS:L3:S1: voxelization ",unit='s'):
        if VoxelizeFilter is None:  
            skin_grid = skin_mesh.voxelized(SpatialStep,max_iter=30).fill().points
        else:
            skin_grid = VoxelizeFilter(skin_mesh,targetResolution=SpatialStep*0.75,GPUBackend=VoxelizeCOMPUTING_BACKEND)
        gc.collect()
    
    x_vec=np.arange(skin_grid[:,0].min(),skin_grid[:,0].max()+SpatialStep,SpatialStep)
    y_vec=np.arange(skin_grid[:,1].min(),skin_grid[:,1].max()+SpatialStep,SpatialStep)
    z_vec=np.arange(skin_grid[:,2].min(),skin_grid[:,2].max()+SpatialStep,SpatialStep)
    
    Corner1=np.array([x_vec[0],y_vec[0],z_vec[0],1]).reshape((4,1))
    Corner2=np.array([x_vec[-1],y_vec[-1],z_vec[-1],1]).reshape((4,1))

    #we will produce one dataset (used only for sanity tests)
    # with the same orientation as the T1 scan and just enclosing the list of points intersected
    AffIJKCorners=np.floor(np.dot(InVAffine,np.hstack((Corner1,Corner2)))).astype(np.int64).T
    AffIJKCornersMin=np.min(AffIJKCorners,axis=0).reshape((4,1))
    NewOrig=np.dot(baseaffine,AffIJKCornersMin)
    
    baseaffine[:,3]=NewOrig.flatten()
    
    
    print('baseaffine',baseaffine)
    RMat4=np.eye(4)
    RMat4[:3,:3]=RMat*SpatialStep
    print('RMat4',RMat4)
   
    baseaffineRot=RMat4   
    
    
    print('baseaffineRot',baseaffineRot)
    
    InVAffine=np.linalg.inv(baseaffine)
    InVAffineRot=np.linalg.inv(baseaffineRot)

    XYZ=skin_grid
    #we make it a Nx4 array
    XYZ=np.hstack((XYZ,np.ones((XYZ.shape[0],1)))).T
    
    #now we prepare the new dataset that is perpendicular to the cone direction
    #first we calculate the indexes i,j,k
    AffIJK=np.round(np.dot(InVAffineRot,XYZ)).astype(np.int64).T
    NewOrig=baseaffineRot @np.array([AffIJK[:,0].min(),AffIJK[:,1].min(),AffIJK[:,2].min(),1]).reshape((4,1))
    baseaffineRot[:,3]=NewOrig.flatten()
    InVAffineRot=np.linalg.inv(baseaffineRot)
    
    ALoc=np.ones((4,1))
    ALoc[:3,0]=np.array(Location)
    XYZ=np.hstack((XYZ,ALoc))
    AffIJK=np.round(np.dot(InVAffineRot,XYZ)).astype(np.int64).T
    
    LocFocalPoint=AffIJK[-1,:3] #we recover the location in pixels of the intended target
          
    ## This is the box that covers the minimal volume
    DimsBox=np.zeros((3))
    DimsBox[0:2]=FOVDiameter
    DimsBox[2]+=FOVLength
    TransformationBox=np.eye(4)

    BoxFOV=creation.box(DimsBox,
                        transform=TransformationBox)
    BoxFOV.apply_transform(CumulativeTransform)
    S1_file_manager.save_file(file_data=BoxFOV,filename=os.path.dirname(T1Conformal_nii)+os.sep+prefix+'_box_FOV.stl')
      
    ##################### And we repeat and complete data extraction
    baseaffine=T1Conformal.affine.copy()
    baseaffine[0,0]*=SpatialStep
    baseaffine[1,1]*=SpatialStep
    baseaffine[2,2]*=SpatialStep

    skull_mesh = S1_file_manager.load_file(skull_stl)
    csf_mesh = S1_file_manager.load_file(csf_stl)
    skin_mesh = skin_mesh_full
    del skin_mesh_full

    if bApplyBOXFOV:
        skull_mesh=DoIntersect(skull_mesh,BoxFOV,bForceUseBlender=bForceUseBlender)
        gc.collect()
        csf_mesh  =DoIntersect(csf_mesh,  BoxFOV,bForceUseBlender=bForceUseBlender)
        gc.collect()
        skin_mesh =DoIntersect(skin_mesh, BoxFOV,bForceUseBlender=bForceUseBlender)
        gc.collect()
    
    #we first subtract to find the pure bone region
    if VoxelizeFilter is None:
        while(True):
            try:
                with CodeTimer("CTS:L3:S1: cpu skull voxelization",unit='s'):
                    skull_grid = skull_mesh.voxelized(SpatialStep*0.75,max_iter=30).fill().points.astype(np.float32)
                with CodeTimer("CTS:L3:S1: cpu voxelization",unit='s'):
                    csf_grid = csf_mesh.voxelized(SpatialStep*0.75,max_iter=30).fill().points.astype(np.float32)
                with CodeTimer("CTS:L3:S1: cpu voxelization",unit='s'):
                    skin_grid = skin_mesh.voxelized(SpatialStep*0.75,max_iter=30).fill().points.astype(np.float32)
                break
            except AttributeError as err:
                print("Repeating CSG boolean since once in while it returns an scene instead of a mesh....")
                print(err)
            else:
                raise err
    else:
        with CodeTimer("CTS:L3:S1: skull voxelization",unit='s'):
            skull_grid = VoxelizeFilter(skull_mesh,targetResolution=SpatialStep*0.75,GPUBackend=VoxelizeCOMPUTING_BACKEND)
            gc.collect()
        with CodeTimer("CTS:L3:S1: brain voxelization",unit='s'):
            csf_grid = VoxelizeFilter(csf_mesh,targetResolution=SpatialStep*0.75,GPUBackend=VoxelizeCOMPUTING_BACKEND)
            gc.collect()
        with CodeTimer("CTS:L3:S1: skin voxelization",unit='s'):
            skin_grid = VoxelizeFilter(skin_mesh,targetResolution=SpatialStep*0.75,GPUBackend=VoxelizeCOMPUTING_BACKEND)
            gc.collect()
        
    
    #we obtain the list of Cartesian voxels in the whole skin region intersected by the cone    
        
    x_vec=np.arange(skin_grid[:,0].min(),skin_grid[:,0].max()+SpatialStep,SpatialStep)
    y_vec=np.arange(skin_grid[:,1].min(),skin_grid[:,1].max()+SpatialStep,SpatialStep)
    z_vec=np.arange(skin_grid[:,2].min(),skin_grid[:,2].max()+SpatialStep,SpatialStep)
    
    Corner1=np.array([x_vec[0],y_vec[0],z_vec[0],1]).reshape((4,1))
    Corner2=np.array([x_vec[-1],y_vec[-1],z_vec[-1],1]).reshape((4,1))
    
    #we will produce one dataset (used only for sanity tests)
    # with the same orientation as the T1 scan and just enclosing the list of points intersected
    AffIJKCorners=np.floor(np.dot(InVAffine,np.hstack((Corner1,Corner2)))).astype(np.int64).T
    AffIJKCornersMin=np.min(AffIJKCorners,axis=0).reshape((4,1))
    NewOrig=np.dot(baseaffine,AffIJKCornersMin)
    
    baseaffine[:,3]=NewOrig.flatten()
    
    
    print('baseaffine',baseaffine)
    baseaffineRot=baseaffine.copy()
    RMat4=np.eye(4)
    RMat4[:3,:3]=RMat*SpatialStep
    print('RMat4',RMat4)
    
    
    baseaffineRot=RMat4
    
    print('baseaffineRot',baseaffineRot)
    
    InVAffine=np.linalg.inv(baseaffine)
    InVAffineRot=np.linalg.inv(baseaffineRot)
    InVAffineRot=InVAffineRot.astype(skin_grid.dtype)    

    GPUMasks=None
    if VoxelizeFilter is not None and VoxelizeCOMPUTING_BACKEND=='CUDA' and skin_grid.dtype==np.float32 and skull_grid.dtype==np.float32 and csf_grid.dtype==np.float32:
        with CodeTimer("CTS:L3:S1: gpu masking",unit='s'):
            GPUMasks=_CudaMasksFromPoints(skin_grid,skull_grid,csf_grid,InVAffineRot,baseaffineRot,Location,
                                          Device=getattr(VoxelizeFilter,'__globals__',{}).get('ctx'))
    if GPUMasks is not None:
        BinMaskConformalSkinRot,BinMaskConformalSkullRot,BinMaskConformalCSFRot,LocFocalPoint,InVAffineRot,NewBaseAffine=GPUMasks
        baseaffineRot[:,3]=NewBaseAffine[:,3]
        del GPUMasks
        del skin_grid
        del skull_grid
        del csf_grid
        gc.collect()
    else:
        with CodeTimer("CTS:L3:S1: skin masking",unit='s'):
            XYZ=skin_grid
            XYZ=np.hstack((XYZ,np.ones((XYZ.shape[0],1),dtype=skin_grid.dtype))).T
            #now we prepare the new dataset that is perpendicular to the cone direction
            AffIJK=np.round(np.dot(InVAffineRot,XYZ)).astype(np.int64).T
            NewOrig=baseaffineRot @np.array([AffIJK[:,0].min(),AffIJK[:,1].min(),AffIJK[:,2].min(),1]).reshape((4,1))
            baseaffineRot[:,3]=NewOrig.flatten()
            InVAffineRot=np.linalg.inv(baseaffineRot)
            InVAffineRot=InVAffineRot.astype(skin_grid.dtype)
            del AffIJK
            ALoc=np.ones((4,1),dtype=skin_grid.dtype)
            ALoc[:3,0]=np.array(Location,dtype=skin_grid.dtype)
            XYZ=np.hstack((XYZ,ALoc))
            AffIJK=np.round(np.dot(InVAffineRot,XYZ)).astype(np.int64).T
            
            LocFocalPoint=AffIJK[-1,:3]
            
            BinMaskConformalSkinRot=np.zeros(np.max(AffIJK,axis=0)[:3]+1,np.int8)
            BinMaskConformalSkinRot[AffIJK[:,0],AffIJK[:,1],AffIJK[:,2]]=1

        del XYZ
        del skin_grid
        gc.collect()

        t0=time.time()
        with CodeTimer("CTS:L3:S1: skull masking",unit='s'):
            XYZ=skull_grid
            XYZ=np.hstack((XYZ,np.ones((XYZ.shape[0],1),dtype=skull_grid.dtype))).T
            AffIJK=np.round(np.dot(InVAffineRot,XYZ)).astype(np.int64).T
            BinMaskConformalSkullRot=np.zeros_like(BinMaskConformalSkinRot)
            inds=(AffIJK[:,0]<BinMaskConformalSkullRot.shape[0])&\
                 (AffIJK[:,1]<BinMaskConformalSkullRot.shape[1])&\
                 (AffIJK[:,2]<BinMaskConformalSkullRot.shape[2])
            AffIJK=AffIJK[inds,:]
            BinMaskConformalSkullRot[AffIJK[:,0],AffIJK[:,1],AffIJK[:,2]]=1
        del AffIJK
        del XYZ
        del skull_grid
        gc.collect()

        with CodeTimer("CTS:L3:S1: csf masking",unit='s'):
            XYZ=csf_grid
            XYZ=np.hstack((XYZ,np.ones((XYZ.shape[0],1),dtype=csf_grid.dtype))).T
            AffIJK=np.round(np.dot(InVAffineRot,XYZ)).astype(np.int64).T
            BinMaskConformalCSFRot=np.zeros(BinMaskConformalSkinRot.shape,np.uint8)
            inds=(AffIJK[:,0]<BinMaskConformalSkullRot.shape[0])&\
                 (AffIJK[:,1]<BinMaskConformalSkullRot.shape[1])&\
                 (AffIJK[:,2]<BinMaskConformalSkullRot.shape[2])
            AffIJK=AffIJK[inds,:]
            BinMaskConformalCSFRot[AffIJK[:,0],AffIJK[:,1],AffIJK[:,2]]=1
       
        del AffIJK
        del XYZ
        del csf_grid
        gc.collect()

    FinalMask=BinMaskConformalSkinRot

    T1W_resampled_fname=os.path.dirname(T1Conformal_nii)+os.sep+prefix+'T1W_Resampled.nii.gz'
    with CodeTimer("CTS:L3:S1: resampling T1 to mask",unit='s'):
        T1TargetMap=(FinalMask.shape,FlippedAffine(FinalMask.shape,baseaffineRot,bFlipINifti,bFlipJNifti))
        if ResampleFilter is None:
            T1Resampled=processing.resample_from_to(T1Conformal,T1TargetMap,mode='constant',order=0,cval=T1Conformal.get_fdata(dtype=np.float32).min())
        else:
            T1Resampled=ResampleFilter(T1Conformal,T1TargetMap,mode='constant',order=0,cval=T1Conformal.get_fdata(dtype=np.float32).min(),GPUBackend=ResampleFilterCOMPUTING_BACKEND)
        S1_file_manager.save_file(file_data=T1Resampled,filename=T1W_resampled_fname)
        del T1Resampled

    #Now we deal if CT or ZTE has beegn given as input
    if CT_or_ZTE_input is  None:
        with CodeTimer("CTS:L3:S1: Final Mask gen without CT/ZTE", unit="s"):
            FinalMask[BinMaskConformalSkullRot==1]=2 #cortical
            FinalMask[BinMaskConformalCSFRot==1]=4#brain
    else:
        if bReuseFiles:
            # Grab previously generated mask
            fct = S1_file_manager.load_file(prevoutputfilenames['ReuseMask'])

            # Load in appropriate rCT and resave fct under current file name
            if CTType in [2,3]:
                rCT = S1_file_manager.load_file(outputfilenames['pCTfname'])
                S1_file_manager.save_file(file_data=fct,filename=outputfilenames['ReuseMask'],precursor_files=outputfilenames['pCTfname'])
            else:
                if CoregCT_MRI == 0:
                    rCT = S1_file_manager.load_file(inputfilenames['ExtraScan'])
                    S1_file_manager.save_file(file_data=fct,filename=outputfilenames['ReuseMask'],precursor_files=[outputfilenames['ReuseSimbNIBS'],outputfilenames['Skull_STL'],outputfilenames['CSF_STL'],outputfilenames['Skin_STL']])
                elif CoregCT_MRI == 1:
                    rCT = S1_file_manager.load_file(outputfilenames['CTInT1W'])
                    S1_file_manager.save_file(file_data=fct,filename=outputfilenames['ReuseMask'],precursor_files=outputfilenames['CTInT1W'])
                else:
                    rCT = S1_file_manager.load_file(outputfilenames['T1WinCT'])
                    S1_file_manager.save_file(file_data=fct,filename=outputfilenames['ReuseMask'],precursor_files=outputfilenames['T1WinCT'])

            rCTdata=rCT.get_fdata(dtype=np.float32)
            if CTType in [1,2,3]:
                rCTdata[rCTdata>HUCapThreshold]=HUCapThreshold
        else:
            coreg_params=_CoregParams(CTType,ElastixOptimizer,bInvertZTE,
                                      None if ResampleFilter is None else ResampleFilterCOMPUTING_BACKEND)
            if CTType in [2,3]:
                print('Processing ZTE/PETRA to pCT')
                bIsPetra = CTType==3
                with CodeTimer("CTS:L3:S1: Bias and coregistration ZTE/PETRA to T1",unit='s'):
                    coreg_result,coreg_cached=_RunCoregCached(S1_file_manager,T1Conformal_nii,CTType,coreg_params,bForceFullRecalculation,
                                                              lambda: CTZTEProcessing.BiasCorrecAndCoreg(T1Conformal_nii,
                                                                                                          TMaskItk,
                                                                                                          S1_file_manager,
                                                                                                          ElastixOptimizer,
                                                                                                          bIsPetra=bIsPetra,
                                                                                                          bInvertZTE=bInvertZTE))
                    if coreg_cached is None:
                        rT1,rZTE=coreg_result
                    else:
                        rT1,rZTE=_ReuseZTECoreg(S1_file_manager,coreg_cached)
                with CodeTimer("CTS:L3:S1: Conversion ZTE/PETRA to pCT",unit='s'):
                    rCT = CTZTEProcessing.ConvertZTE_PETRA_pCT(rT1,
                                                               rZTE,
                                                               TMaskItk,
                                                               S1_file_manager,
                                                               bIsPetra=bIsPetra,
                                                               PetraMRIPeakDistance=PetraMRIPeakDistance,
                                                               PetraNPeaks=PetraNPeaks,
                                                               bGeneratePETRAHistogram=bGeneratePETRAHistogram,
                                                               PETRASlope=PETRASlope,
                                                               PETRAOffset=PETRAOffset,
                                                               ZTESlope=ZTESlope,
                                                               ZTEOffset=ZTEOffset)
                gc.collect()
            else:
                with CodeTimer("CTS:L3:S1: Coregistration CT to T1",unit='s'):
                    rCT,coreg_cached=_RunCoregCached(S1_file_manager,T1Conformal_nii,CTType,coreg_params,bForceFullRecalculation,
                                                     lambda: CTZTEProcessing.CTCorreg(T1Conformal_nii,
                                                                                      S1_file_manager,
                                                                                      ElastixOptimizer,
                                                                                      ResampleFilter,
                                                                                      ResampleFilterCOMPUTING_BACKEND))
                    if coreg_cached is not None:
                        rCT=S1_file_manager.load_file(outputfilenames['CTInT1W'])
                gc.collect()
            rCTdata=rCT.get_fdata(dtype=np.float32)
            hist = np.histogram(rCTdata[rCTdata>TypeThresold],bins=15)
            print('*'*40)
            if CTType in [1,2,3]:
                title = "CT HU"
            else:
                title= "Density"
            print_hist(hist, title=title, symbols=r"=",fg_colors="0",bg_colors="0",columns=80)
            if CTType in [1,2,3]:
                rCTdata[rCTdata>HUCapThreshold]=HUCapThreshold #we threshold only CT-type data

            fct=nibabel.Nifti1Image((rCTdata>TypeThresold).astype(np.float32), affine=rCT.affine)

            if CTType in [2,3]:
                S1_file_manager.save_file(file_data=fct,filename=outputfilenames['ReuseMask'],precursor_files=outputfilenames['pCTfname'])
            else:
                if CoregCT_MRI == 0:
                    S1_file_manager.save_file(file_data=fct,filename=outputfilenames['ReuseMask'],precursor_files=[outputfilenames['ReuseSimbNIBS'],outputfilenames['Skull_STL'],outputfilenames['CSF_STL'],outputfilenames['Skin_STL']])
                elif CoregCT_MRI == 1:
                    S1_file_manager.save_file(file_data=fct,filename=outputfilenames['ReuseMask'],precursor_files=outputfilenames['CTInT1W'])
                else:
                    S1_file_manager.save_file(file_data=fct,filename=outputfilenames['ReuseMask'],precursor_files=outputfilenames['T1WinCT'])            

        mask_nifti2 = nibabel.Nifti1Image(FinalMask, affine=baseaffineRot)

        ############
        with CodeTimer("CTS:L3:S1: CT extrapol",unit='s'):
            print('rCTdata range',rCTdata.min(),rCTdata.max())
            rCT = nibabel.Nifti1Image(rCTdata, rCT.affine, rCT.header)
            if ResampleFilter is None:
                nCT=processing.resample_from_to(rCT,mask_nifti2,mode='constant',cval=rCTdata.min())
            else:
                nCT=ResampleFilter(rCT,mask_nifti2,mode='constant',cval=rCTdata.min(),GPUBackend=ResampleFilterCOMPUTING_BACKEND)

            gc.collect()

            RatioCTVoxels=np.ceil(2.0/np.array(nCT.header.get_zooms())).astype(int) # 1 mm distance

            ndataCT=np.ascontiguousarray(nCT.get_fdata(dtype=np.float32))
            if CTType in [1,2,3]:
                ndataCT[ndataCT>HUCapThreshold]=HUCapThreshold
            print('ndataCT range',ndataCT.min(),ndataCT.max())
            
            if not bDisableCTMedianFilter:
                with CodeTimer("CTS:L3:S1: median filter CT/Density",unit='s'):
                    print('Theshold for bone',TypeThresold)
                    if MedianFilter is None:
                        fct=ndimage.median_filter(ndataCT>TypeThresold,7,mode='constant',cval=0)
                    else:
                        fct=MedianFilter(np.ascontiguousarray(ndataCT>TypeThresold).astype(np.uint8),7,GPUBackend=MedianCOMPUTING_BACKEND)
                    gc.collect()
            else:
                fct = ndataCT>TypeThresold
            
            sf2=np.round((np.ones(3)*5)/mask_nifti2.header.get_zooms()).astype(int)
            with CodeTimer("CTS:L3:S1: binary closing CT/Density",unit='s'):
                fct = BinaryClosingFilter(fct, structure=np.ones(sf2,dtype=int), GPUBackend=BinaryClosingFilterCOMPUTING_BACKEND)
                gc.collect()
            nfct=fct!=0

            with CodeTimer("CTS:L3:S1: label CT",unit='s'):
                if LabelImage is None:
                    label_img=label(nfct)
                else:
                    label_img = LabelImage(nfct, GPUBackend=LabelImageCOMPUTING_BACKEND)
                regions= regionprops(label_img)
                regions=sorted(regions,key=lambda d: d.area)
                nfct=label_img==regions[-1].label
                gc.collect()

            ndataCTForAir=ndataCT.copy()
            ndataCT[nfct==False]=0

        with CodeTimer("CTS:L3:S1: CT/Density binary_dilation",unit='s'):
            BinMaskConformalCSFRot= _BinaryDilation(BinMaskConformalCSFRot,6)
            gc.collect()
        
        FinalMask[BinMaskConformalCSFRot]=4  
        FinalMask[BinMaskConformalSkullRot==1]=4
        #brain
        FinalMask[nfct]=2  #bone
        #we do a cleanup of islands of skin that are isolated between the skull region and brain region, we assume all except the largest one are brain tissue
        with CodeTimer("CTS:L3:S1: Labeling",unit='s'):
            if LabelImage is None:
                label_img = label(FinalMask==1)
            else:
                label_img = LabelImage(FinalMask==1, GPUBackend=LabelImageCOMPUTING_BACKEND)
            gc.collect()
        
        with CodeTimer("CTS:L3:S1: regionprops",unit='s'):
            regions= regionprops(label_img)

        print("number of skin region islands", len(regions))
        regions=sorted(regions,key=lambda d: d.area)
        AllLabels=[]
        for l in regions[:-1]:
            if bApplyBOXFOV is  False:
                AllLabels.append(l.label)
            else:
                if l.area < 0.1*regions[-1].area: #in subvolumes, often the far field region is bigger than the near field
                    AllLabels.append(l.label)

        FinalMask[np.isin(label_img,np.array(AllLabels))]=4
            
        CTBone=ndataCT[nfct]
        CTBone[CTBone<TypeThresold]=TypeThresold #we cut off to avoid problems in acoustic sim
        ndataCT[nfct]=CTBone

        maxData=ndataCT[nfct].max()
        minData=ndataCT[nfct].min()
        
        A=maxData-minData
        M = 2**CT_quantification-1
        ResStep=A/M 
        qx = ResStep *  np.round( (M/A) * (ndataCT[nfct]-minData) )+ minData
        ndataCT[nfct]=qx
        UniqueHU=np.unique(ndataCT[nfct])
        print('Unique CT/Density values',len(UniqueHU))
        CTCalfname = os.path.dirname(T1Conformal_nii)+os.sep+prefix+'CT-cal.npz'
        S1_file_manager.save_file(file_data=None,filename=CTCalfname,UniqueHU=UniqueHU)

        with CodeTimer("CTS:L3:S1: Mapping unique values",unit='s'):
            if MapFilter is None:
                ndataCTMap=np.zeros(ndataCT.shape,np.uint32)
                for n,d in enumerate(UniqueHU):
                    ndataCTMap[ndataCT==d]=n
                ndataCTMap[nfct==False]=0
            else:
                ndataCTMap=MapFilter(ndataCT,nfct.astype(np.uint8),UniqueHU,GPUBackend=MapFilterCOMPUTING_BACKEND)

            gc.collect()

            nCT=nibabel.Nifti1Image(ndataCTMap, nCT.affine)

            ndataCTMap,finalCTaffine=ApplyFlipping(ndataCTMap, nCT.affine,bFlipINifti,bFlipJNifti)
            nCTFinal=nibabel.Nifti1Image(ndataCTMap, finalCTaffine)
            S1_file_manager.save_file(file_data=nCTFinal,filename=outputfilenames['CTfname'],precursor_files=outputfilenames['ReuseMask'])

        if bExtractAirRegions:
            with CodeTimer("CTS:L3:S1: Extracting air regions",unit='s'):
                AirRegions=(ndataCTForAir >= RegionAirCT[0]) & (ndataCTForAir <= RegionAirCT[1])
                if MedianFilter is None:
                    AirRegions=ndimage.median_filter(AirRegions.astype(np.uint8),3)
                else:
                    AirRegions=MedianFilter(AirRegions.astype(np.uint8),3,GPUBackend=MedianCOMPUTING_BACKEND)

                if LabelImage is None:
                    label_img = label(AirRegions==1)
                else:
                    label_img = LabelImage(AirRegions==1, GPUBackend=LabelImageCOMPUTING_BACKEND)
                regions= regionprops(label_img)
                regions=sorted(regions,key=lambda d: d.area)
                AirRegions[label_img==regions[-1].label]=0 #we turn off air around head
                AirRegions,affineair=ApplyFlipping(AirRegions,nCT.affine,bFlipINifti,bFlipJNifti)
                AirRegions=nibabel.Nifti1Image(AirRegions, affineair)
                outname=os.path.dirname(T1Conformal_nii)+os.sep+prefix+'AirRegions.nii.gz'

                AirRegions.to_filename(outname)
                _rec_artifact(outname)

    with CodeTimer("CTS:L3:S1: final median filter ",unit='s'):
        if CT_or_ZTE_input is not None:
            FinalMask[FinalMask==2]=1
        if MedianFilter is None:
            FinalMask=ndimage.median_filter(FinalMask.astype(np.uint8),7)
        else:
            FinalMask=MedianFilter(FinalMask.astype(np.uint8),7,GPUBackend=MedianCOMPUTING_BACKEND)
        gc.collect()
    if CT_or_ZTE_input is not None:
        FinalMask[nfct]=2

        with CodeTimer("CTS:L3:S1: Second Labeling",unit='s'):
            if LabelImage is None:
                label_img = label(FinalMask==1)
            else:
                label_img = LabelImage(FinalMask==1, GPUBackend=LabelImageCOMPUTING_BACKEND)
            gc.collect()
        
        with CodeTimer("CTS:L3:S1: second regionprops",unit='s'):
            regions= regionprops(label_img)

        print("second number of skin region islands", len(regions))
        regions=sorted(regions,key=lambda d: d.area)
        AllLabels=[]
        for l in regions[:-1]:
            if bApplyBOXFOV is  False:
                AllLabels.append(l.label)
            else:
                if l.area < 0.1*regions[-1].area: #in subvolumes, often the far field region is bigger than the near field
                    AllLabels.append(l.label)

        FinalMask[np.isin(label_img,np.array(AllLabels))]=4

    #we extract back the bone part
    BinMaskConformalSkullRot=FinalMask==2
    LineViewBone=BinMaskConformalSkullRot[LocFocalPoint[0],LocFocalPoint[1],LocFocalPoint[2]:]
    #we erode to establish the section of bone associated with trabecular
    DegreeErosion=int(np.round(LineViewBone.sum()*(1-TrabecularProportion)))
    print('DegreeErosion',DegreeErosion)
    if DegreeErosion !=0:
        Trabecula=_BinaryErosion(BinMaskConformalSkullRot,DegreeErosion)
        FinalMask[Trabecula]=3 #trabecula
    else:
        print('*************'*4)
        print('WARNING '*4)
        print('Conditions indicate that the whole bone region is considered trabecular.')
        print('Consider reducing fraction of trabecular bone in Advanced options.')
        print('*************'*4)
        
        #in case it is 0, it means all layer is trabeclar
        FinalMask[BinMaskConformalSkullRot]=3 #trabecula
    
    FinalMask[LocFocalPoint[0],LocFocalPoint[1],LocFocalPoint[2]]=5 #focal point location

    if CT_or_ZTE_input is not None:
        with CodeTimer("CTS:L3:S1: Final cleanup of prefocal region",unit='s'):
            FinalMask=np.flip(FinalMask,axis=2)
            Rloc = np.array(np.where(FinalMask==5)).flatten()
            Prefocal=FinalMask[:,:,:Rloc[2]]
            if Prefocal.shape[2]>0:
                IsBone=(Prefocal==2) | (Prefocal==3)
                FirstBone=np.where(IsBone.any(axis=2),np.argmax(IsBone,axis=2),0)
                BeforeBone=np.arange(Prefocal.shape[2])[None,None,:]<FirstBone[:,:,None]
                Prefocal[BeforeBone & (Prefocal==4)]=1
            
            FinalMask=np.flip(FinalMask,axis=2)

    if bSegmentBrainTissue:

        # we just need an empty file to pass matrx size and affine
        emptyNifti =   nibabel.Nifti1Image(FinalMask*0, affine=baseaffineRot)

        with CodeTimer("CTS:L3:S1: Upscaling final tissue to recover GM and WM masks",unit='s'):
            with tempfile.TemporaryDirectory() as tmpdirname:
                ename=os.path.join(tmpdirname,'empty.nii.gz')
                emptyNifti.to_filename(ename)
                outname = os.path.join(tmpdirname,'out.nii.gz')
                RunMeshConv(ename,mshfile,outname,SimbNINBSRoot=SimbNINBSRoot)
                upScaleMask=nibabel.load(outname).get_fdata().astype(np.int8)
                gc.collect()
        
        FinalMask2=FinalMask.copy()
        FinalMask2[upScaleMask==1]=6 #white matter
        FinalMask2[upScaleMask==2]=7 #gray matter
        FinalMask2[upScaleMask==3]=8 #CSF
        for n in range(6):
            if n!=4:
                FinalMask2[FinalMask==n]=n

        MaskData=FinalMask2
    else:
        MaskData=FinalMask

    MaskData,baseaffineRot=ApplyFlipping(MaskData,baseaffineRot,bFlipINifti,bFlipJNifti)

    mask_nifti2 = nibabel.Nifti1Image(MaskData, affine=baseaffineRot)
    
    outname=os.path.dirname(T1Conformal_nii)+os.sep+prefix+'BabelViscoInput.nii.gz'
    S1_file_manager.save_file(file_data=mask_nifti2,filename=outname)
    

    # Ensure all files have been saved before moving on
    S1_file_manager.shutdown()

    return FinalMask,S1_file_manager.output_files
