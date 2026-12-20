import os
import traceback

FIX_TIMEOUT = 1800


def CleanMeshFile(infile, outfile):
    try:
        import pymeshfix
        pymeshfix.clean_from_file(infile, outfile)
    except BaseException:
        with open(outfile + '.err', 'w') as f:
            f.write(traceback.format_exc())
        raise


def StartMeshFix(inmesh, tmpdirname, name):
    import multiprocessing
    from Utils.worker_process import StartWorkerProcess
    infile = os.path.join(tmpdirname, name + '__in.stl')
    outfile = os.path.join(tmpdirname, name + '__out.stl')
    inmesh.export(infile)
    process = multiprocessing.get_context('spawn').Process(target=CleanMeshFile, args=(infile, outfile), name='meshfix-' + name, daemon=True)
    try:
        StartWorkerProcess(process)
    except Exception as e:
        print('WARNING: could not start mesh fix process, fixing in this process:', e)
        process = None
    return process, outfile


def StopMeshFixes(jobs):
    for process, _ in jobs:
        if process is not None and process.is_alive():
            process.terminate()
    for process, _ in jobs:
        if process is not None:
            process.join(10)


def FinishMeshFix(job, inmesh, fallback):
    import trimesh
    process, outfile = job
    if process is None:
        return fallback(inmesh)
    process.join(FIX_TIMEOUT)
    if process.is_alive():
        print('WARNING: mesh fix process did not finish in', FIX_TIMEOUT, 's, fixing in this process')
        StopMeshFixes([job])
        return fallback(inmesh)
    if process.exitcode != 0 or not os.path.isfile(outfile):
        print('WARNING: mesh fix process failed with exit code', process.exitcode, ', fixing in this process')
        if os.path.isfile(outfile + '.err'):
            with open(outfile + '.err') as f:
                print(f.read())
        return fallback(inmesh)
    return trimesh.load_mesh(outfile)
