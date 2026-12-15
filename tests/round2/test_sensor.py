# Copyright (c) 2026-2027 zh
"""真实物理缓存、传感器和控制器分界的反事实测试。
用法：bash scripts/build_round2.sh
      PYTHONPATH=. .venv/bin/python -B -m unittest discover -s tests/round2 -p test_sensor.py -v
"""
import ctypes as ct
from pathlib import Path
import subprocess
import tempfile
import unittest

import mujoco
import numpy as np

from src.round2.physics import LOG, ROOT, Pool, make_model


# 与实际运行入口共用 Readout、Sensor、Pool。只允许在测试代码接触仿真私有字段。
FIXTURE = r"""
#include "src/round2/batch.cpp"
extern "C" int contaminate(const mjModel* nominal, int which, int n, const double* reading, double* out) {
    Pool pool(nominal,1,1);
    mjModel* real = pool.model[0];
    mjData* state = pool.state[0];
    mjData* scratch = pool.scratch[0];
    Row& row = pool.rows[0];
    row.reader.start(109,1.);
    int changed=0;
    for(int k=0;k<n;k++){
        const double* raw = reading+42*k;
        std::copy_n(q0,12,state->ctrl);
        std::copy_n(raw+6,12,state->qpos+7);
        if(which==1){
            state->qvel[0]=1e4-k;
            state->qvel[1]=-2e5;
            state->qacc[1]=1e7;
            state->qpos[3]=0;
            state->qpos[4]=1;
            state->sensordata[3]=1e3;
            state->sensordata[9]=-1e3;
            changed=1;
        }
        if(which==2){
            float spec[5]={float(1+k%9),.07f,-.08f,.25f,.27f};
            pool.change(0,spec,scratch);
            changed=real->body_mass[pool.payload]>0.5 && real->geom_friction[pool.feet[1]*3]<.3
                    && real->actuator_forcerange[1]<7. && real->body_pos[3*pool.payload]>.06;
        }
        if(which==3){
            std::fill_n(state->qfrc_constraint,18,1e5+k);
            changed=1;
        }
        if(which==4){
            state->qpos[2]=.23;
            mj_forward(real,state);
            changed |= state->ncon>0 && state->nefc>0;
            std::fill_n(state->efc_force,state->nefc,-1e3-k);
            std::fill_n(state->cfrc_ext,6*real->nbody,1e4+k);
            std::fill_n(state->site_xpos,3*real->nsite,3e4);
        }
        if(which==5){
            float spec[5]={float(1+k%9),-.02f,.07f,.35f,.33f};
            pool.change(0,spec,scratch);
            std::fill_n(scratch->qpos,19,444.);
            std::fill_n(scratch->qvel,18,-777.);
            std::fill_n(scratch->qacc,18,555.);
            std::fill_n(scratch->qfrc_constraint,18,1e6);
            std::fill_n(scratch->sensordata,nominal->nsensordata,1e8);
            changed=1;
        }
        std::copy_n(raw,3,state->sensordata);
        std::copy_n(raw+3,3,state->sensordata+6);
        std::copy_n(raw+30,12,state->actuator_force);
        row.reader.sample(state,raw+6,row.packet,k==0);
        row.estimator.update(pool.nom,scratch,row.packet,row.obs);
        std::copy_n(row.packet,54,out+116*k);
        std::copy_n(row.obs,62,out+116*k+54);
    }
    return changed;
}
extern "C" int switched_model(const mjModel* nominal) {
    Pool pool(nominal,1,1);
    mjModel* real = pool.model[0];
    mjData* state = pool.state[0];
    float spec[5]={5.,0.,.09,.25,.25};
    state->qpos[2]=.245;
    std::copy_n(q0,12,state->qpos+7);
    std::copy_n(q0,12,state->ctrl);
    state->ctrl[0]=2.;
    state->qvel[0]=.33;
    mj_forward(real,state);
    double old[19];
    std::copy_n(state->qpos,19,old);
    pool.change(0,spec,pool.scratch[0]);
    int ok=0;
    if(std::equal(old,old+19,state->qpos) && state->qvel[0]==.33) ok|=1;
    mj_forward(real,state);
    if(std::abs(mj_getTotalmass(real)-mj_getTotalmass(nominal)-5.)<2e-6 &&
       std::abs(state->xpos[3*pool.payload+1]-.09)<1e-6) ok|=2;
    if(std::abs(state->actuator_force[0]-23.7*.25)<1e-6) ok|=4;
    for(int i=0; i<state->ncon; ++i) {
        auto& c=state->contact[i];
        if((c.geom[0]==pool.feet[0] || c.geom[1]==pool.feet[0]) &&
           std::abs(c.friction[0]-.25)<1e-6) ok|=8;
    }
    if(nominal->body_mass[pool.payload]<1.e-5 && nominal->actuator_forcerange[1]>20
       && nominal->geom_friction[3*pool.feet[0]]==1.) ok|=16;
    return ok;
}
"""


def static_packets(m, count=128):
    """名义静止站立测例；足端向上 35 N，编码器/力矩理想值只用于单元标定。"""
    d = mujoco.MjData(m)
    d.qpos[7:] = [.1,.9,-1.8,-.1,.9,-1.8]*2
    mujoco.mj_forward(m,d)
    tau = d.qfrc_bias[6:].copy()
    jac = np.zeros((3,18))
    for leg in ('FL','FR','RL','RR'):
        pt = d.site(leg).xpos.copy()
        pt[2] -= .022
        mujoco.mj_jac(m,d,jac,None,pt,m.site(leg).bodyid[0])
        tau -= 35*jac[2,6:]
    return np.tile(np.r_[[0.,0,0,0,0,9.81], d.qpos[7:], np.zeros(12), tau, tau], (count,1))


class TestSensorIsolation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        LOG.mkdir(parents=True,exist_ok=True)
        cls.tmp = tempfile.TemporaryDirectory(prefix='sensor_test_',dir=LOG)
        cls.addClassCleanup(cls.tmp.cleanup)
        out = Path(cls.tmp.name) / 'sensor_suite.so'
        mj = Path(mujoco.__file__).parent
        subprocess.run(['g++','-std=c++17','-shared','-fPIC','-O3','-fopenmp',
                        '-I'+str(mj/'include'),'-I'+str(ROOT),'-x','c++','-','-x','none',
                        str(next(mj.glob('libmujoco.so.*'))),'-Wl,-rpath,'+str(mj),'-o',str(out)],
                       input=FIXTURE,text=True,check=True)
        cls.lib = ct.CDLL(str(out))
        p,i = ct.c_void_p,ct.c_int
        cls.lib.contaminate.argtypes = [p,i,i,p,p]
        cls.lib.contaminate.restype = i
        cls.lib.replay_sensor.argtypes = [p,i,p,p]
        cls.lib.replay_sensor.restype = None
        cls.lib.switched_model.argtypes = [p]
        cls.lib.switched_model.restype = i
        cls.model = make_model()
        cls.packets = static_packets(cls.model)
        cls.nominal = cls.run_trial(0)

    @classmethod
    def run_trial(cls, injection):
        raw = np.ascontiguousarray(cls.packets[:,:42])
        out = np.empty((len(raw),116))
        changed = cls.lib.contaminate(cls.model._address,injection,len(raw),raw.ctypes.data,out.ctypes.data)
        if injection and not changed:
            raise AssertionError('Injection did not exercise requested field')
        return out

    def replay(self, packets):
        out = np.empty((len(packets),62))
        self.lib.replay_sensor(self.model._address,len(packets),packets.ctypes.data,out.ctypes.data)
        return out

    def test_dynamic_intervention_reaches_simulator_only(self):
        flags = self.lib.switched_model(self.model._address)
        for bit,label in enumerate(('continuity','ballast','torque saturation','active friction','nominal')):
            self.assertTrue(flags & (1<<bit), label)

    def test_velocity_acceleration_and_pose(self):
        np.testing.assert_array_equal(self.run_trial(1),self.nominal)

    def test_real_mass_offset_friction_and_effort(self):
        np.testing.assert_array_equal(self.run_trial(2),self.nominal)

    def test_constraint_force(self):
        np.testing.assert_array_equal(self.run_trial(3),self.nominal)

    def test_contact_state_and_force(self):
        np.testing.assert_array_equal(self.run_trial(4),self.nominal)

    def test_scratch_is_fully_reconstructed(self):
        np.testing.assert_array_equal(self.run_trial(5),self.nominal)

    def test_noise_and_bias_are_active(self):
        errors = self.nominal[:,:42]-self.packets[:,:42]
        for group in np.split(errors,[3,6,18,30],axis=1):
            self.assertGreater(group.std(0).min(),0.)
            self.assertGreater(np.abs(group.mean(0)).max(),0.)

    def test_future_packet_has_no_effect(self):
        changed = self.packets.copy()
        changed[95:,:3] += .6
        x,y = self.replay(self.packets),self.replay(changed)
        np.testing.assert_array_equal(x[:95],y[:95])
        self.assertGreater(np.linalg.norm(y[-1,3:6]-x[-1,3:6]),.05)

    def test_foot_velocity_reduces_support_confidence(self):
        ref = self.replay(self.packets)
        np.testing.assert_allclose(ref[-1,3:6],[0,0,-1],atol=1e-8)
        np.testing.assert_allclose(ref[-1,54:56],0,atol=1e-8)
        self.assertGreater(ref[-1,56],.9)
        changed = self.packets.copy()
        changed[-16:,3] += 18.
        slip = self.replay(changed)
        self.assertLess(slip[-1,56],.5)
        self.assertGreater(slip[-1,57],.45)
        self.assertTrue(np.isfinite(slip).all())
        self.assertTrue(np.logical_and(slip[:,56:59]>=0,slip[:,56:59]<=1).all())

    def test_singular_leg_kinematics_are_bounded(self):
        x = self.packets.copy()
        x[:,6:18] = 0.
        x[:,30:42] = [30.,-15.,25.]*4
        x[:,42:] = x[:,30:42]
        y = self.replay(x)
        self.assertTrue(np.isfinite(y).all())
        self.assertLess(np.abs(y[:,30:42]).max(),200.)

    def test_paired_physics_fork_preserves_noise_history_and_parameters(self):
        pool = Pool(2,threads=2)
        self.addCleanup(pool.close)
        params = np.array([[0,0,0,1,1],[7,.04,.07,.4,.25]],np.float32)
        pool.advance(params,seeds=[1,2])
        actions = np.zeros((2,12),np.float32)
        for _ in range(12):
            pool.advance(params,actions)
        pool.fork([0],[1])
        params[1] = params[0]
        for step in range(48):
            if step==8:
                params[:] = [5,0,.06,.7,.25]
            x,y,_ = pool.advance(params,actions)
            np.testing.assert_array_equal(x[0],x[1])
            np.testing.assert_array_equal(y[0],y[1])


if __name__ == '__main__':
    unittest.main()
