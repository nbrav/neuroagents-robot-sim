"""Actual MuJoCo neutral-pose renders; run with python -m checks.render_replica."""
from pathlib import Path
import numpy as np
import mujoco
import zlib, struct

def save_png(path, pixels):
    def chunk(kind, data):
        return struct.pack('>I', len(data))+kind+data+struct.pack('>I', zlib.crc32(kind+data)&0xffffffff)
    h,w,_=pixels.shape
    raw=b''.join(b'\x00'+row.tobytes() for row in pixels)
    path.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b''))
from simulation.replica import ReplicaExperiment
import argparse
parser=argparse.ArgumentParser(description='Render default replica neutral-pose previews')
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
out=args.output;out.mkdir(parents=True,exist_ok=True)
e=ReplicaExperiment();e.d.qpos[e.qadr]=e.home+np.deg2rad([0,0]);mujoco.mj_forward(e.m,e.d)
cam=mujoco.MjvCamera();cam.lookat[:]=[.06,0,.19];cam.distance=.78;cam.azimuth=130;cam.elevation=-15
opt=mujoco.MjvOption();opt.geomgroup[3]=0
with mujoco.Renderer(e.m,height=1000,width=1200) as renderer:
    renderer.update_scene(e.d,camera=cam,scene_option=opt)
    save_png(out/'replica_preview.png', renderer.render())
    cam.azimuth=90
    renderer.update_scene(e.d,camera=cam,scene_option=opt)
    save_png(out/'replica_side.png', renderer.render())
print('Rendered preview and side view.')
