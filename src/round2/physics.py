# Copyright (c) 2026-2027 zh
"""平地物理环境与评估接口。仅将 instruments 返回的观测交给部署代码。"""
import ctypes as ct
import xml.etree.ElementTree as et
from pathlib import Path
import numpy as np
import mujoco as mj

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / 'logs/round2'
F = np.float32


def make_model():
    xml = et.parse(ROOT / 'src/assets/robots/go2/xmls/go2_reference.xml').getroot()
    xml.remove(xml.find('asset'))
    for parent in xml.iter():
        for child in list(parent):
            if child.tag == 'geom' and 'mesh' in child.attrib:
                parent.remove(child)
    et.SubElement(xml,'option',timestep='0.005',solver='CG',iterations='10',ls_iterations='20',
                  integrator='implicitfast',cone='elliptic')
    et.SubElement(xml,'size',memory='512K')
    world = xml.find('worldbody')
    et.SubElement(world,'geom',type='plane',size='0 0 .1',name='ground',solref='.01 1')
    cargo = et.SubElement(world.find("body[@name='base']"),'body',name='cargo',pos='0 0 .10')
    et.SubElement(cargo,'inertial',pos='0 0 0',mass='1e-6',diaginertia='1.73333e-9 3.86667e-9 4.53333e-9')
    for geom in world.iter('geom'):
        geom.set('solref','.01 1')
        if 'foot' in geom.get('name',''):
            geom.attrib.update(condim='3',priority='1',friction='1 .005 .0005')
    actuators = et.SubElement(xml,'actuator')
    for i,joint in enumerate(world.iter('joint')):
        stiff,damp,limit = (40,2,45.43) if i%3==2 else (20,1,23.7)
        et.SubElement(actuators,'position',joint=joint.get('name'),kp=str(stiff),kv=str(damp),
                      forcerange=f'{-limit} {limit}')
    m = mj.MjModel.from_xml_string(et.tostring(xml,encoding='unicode'))
    assert m.nq==19 and m.nu==12 and m.body('cargo').id>0
    assert m.sensor('imu_ang_vel').adr[0]==0 and m.sensor('imu_lin_acc').adr[0]==6
    return m


class Pool:
    def __init__(self, size, mode=0, threads=12):
        self.model=make_model()
        self.lib=ct.CDLL(str(ROOT/'build/round2.so'))
        p,i=ct.c_void_p,ct.c_int
        self.lib.make_pool.argtypes=[p,i,i]
        self.lib.make_pool.restype=p
        self.lib.advance.argtypes=[p,i,p,p,p,ct.c_float,i,p,p,p]
        self.lib.branch_rows.argtypes=[p,i,p,p]
        self.lib.free_pool.argtypes=[p]
        self.lib.replay_sensor.argtypes=[p,i,p,p]
        self.handle=self.lib.make_pool(self.model._address,size,threads)
        self.size=size
        self.mode=mode

    def close(self):
        self.lib.free_pool(self.handle)

    def advance(self, params, action=None, seeds=None, noise=1., teacher=False):
        n=len(params)
        params=np.ascontiguousarray(params,dtype=F)
        assert params.shape==(n,5) and n<=self.size
        if seeds is not None:
            seeds=np.ascontiguousarray(seeds,dtype=np.int32)
            assert seeds.shape==(n,)
            act,ids=None,seeds.ctypes.data
        else:
            action=np.ascontiguousarray(action,dtype=F)
            assert action.shape==(n,12) and np.isfinite(action).all()
            act,ids=action.ctypes.data,None
        obs,score=np.empty((n,62),F),np.empty((n,24),F)
        phys=np.empty((n,80),F) if teacher else None
        self.lib.advance(self.handle,n,params.ctypes.data,act,ids,noise,self.mode,
                         obs.ctypes.data,score.ctypes.data,phys.ctypes.data if teacher else None)
        return obs,score,phys

    def fork(self, src, dst):
        a,b=np.ascontiguousarray(src,np.int32),np.ascontiguousarray(dst,np.int32)
        assert a.shape==b.shape and min(a.min(),b.min())>=0 and max(a.max(),b.max())<self.size
        assert not np.intersect1d(a,b).size and len(np.unique(b))==len(b)
        self.lib.branch_rows(self.handle,len(a),a.ctypes.data,b.ctypes.data)
