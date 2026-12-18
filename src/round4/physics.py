# Copyright (c) 2026-2027 zh
"""第四轮平地仿真。部署仅使用观测、已完成的遥测及其新鲜标志。"""
import ctypes as ct
import numpy as np
from src.round2.physics import ROOT, F, make_model

LOG = ROOT / 'logs/round4'


class Pool:
    def __init__(self, size, threads=12, comp=.1, bandwidth=1.):
        assert size>0 and threads>0 and 0<=comp<=1 and bandwidth>0
        self.model=make_model()
        self.lib=ct.CDLL(str(ROOT/'build/round4.so'))
        p,i=ct.c_void_p,ct.c_int
        self.lib.make_pool.argtypes=[p,i,i,ct.c_double,ct.c_double]
        self.lib.make_pool.restype=p
        self.lib.advance.argtypes=[p,i,p,p,p,ct.c_float,p,p,p]
        self.lib.branch_rows.argtypes=[p,i,p,p]
        self.lib.free_pool.argtypes=[p]
        self.lib.replay_sensor.argtypes=[p,i,p,p]
        self.lib.read_telemetry.argtypes=[p,i,p]
        self.lib.diagnostics.argtypes=[p,i,p]
        self.lib.read_fresh.argtypes=[p,i,p]
        self.lib.read_actuation.argtypes=[p,i,p]
        for func in (self.lib.advance,self.lib.branch_rows,self.lib.free_pool,
                     self.lib.replay_sensor,self.lib.read_telemetry,self.lib.diagnostics,
                     self.lib.read_fresh,self.lib.read_actuation):
            func.restype=None
        self.handle=self.lib.make_pool(self.model._address,size,threads,comp,bandwidth)
        self.size=size


    def close(self):
        self.lib.free_pool(self.handle)

    def advance(self, params, action=None, seeds=None, noise=1., teacher=False):
        """每行是质量、载荷在基座的平面偏移、12 电机比例、4 足摩擦、世界系三力和三矩。"""
        n=len(params)
        params=np.ascontiguousarray(params,dtype=F)
        assert params.shape==(n,25) and n<=self.size
        assert np.isfinite(params).all() and (params[:,0]>=0).all()
        assert (params[:,3:19]>0).all() and (params[:,3:15]<=1).all()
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
        self.lib.advance(self.handle,n,params.ctypes.data,act,ids,noise,
                         obs.ctypes.data,score.ctypes.data,phys.ctypes.data if teacher else None)
        return obs,score,phys

    def telemetry(self,n):
        """四个子步各 12 维重建指令、12 维加噪电机力矩、4 维足端估计法向力。"""
        assert 0<=n<=self.size
        data=np.empty((n,4,28),F)
        self.lib.read_telemetry(self.handle,n,data.ctypes.data)
        return data

    def fresh(self,n):
        """子步接收标记。保持的旧包不为动力学证据提供新样本。"""
        assert 0<=n<=self.size
        data=np.empty((n,4),np.bool_)
        self.lib.read_fresh(self.handle,n,data.ctypes.data)
        return data

    def actuation(self,n):
        """离线核验专用。四个子步的实际目标角、理想请求力矩、理想执行力矩和归一化补偿。"""
        assert 0<=n<=self.size
        data=np.empty((n,4,48),F)
        self.lib.read_actuation(self.handle,n,data.ctypes.data)
        return data

    def diagnostics(self,n):
        """离线核验专用。估计力、接触广义力、偏置、真实执行上限、有效接触摩擦。"""
        assert 0<=n<=self.size
        data=np.empty((n,52),F)
        self.lib.diagnostics(self.handle,n,data.ctypes.data)
        return data

    def fork(self, src, dst):
        a,b=np.ascontiguousarray(src,np.int32),np.ascontiguousarray(dst,np.int32)
        assert a.shape==b.shape and min(a.min(),b.min())>=0 and max(a.max(),b.max())<self.size
        assert not np.intersect1d(a,b).size and len(np.unique(b))==len(b)
        self.lib.branch_rows(self.handle,len(a),a.ctypes.data,b.ctypes.data)
