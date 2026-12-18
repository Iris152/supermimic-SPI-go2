// Copyright (c) 2026-2027 zh
// 内容：复用完整第三轮物理池，仅对离线诊断副本执行末态前向动力学。
// 用法：由 scripts/round4_legacy.py 编译并调用。
#include "../round3/batch.cpp"

extern "C" void refreshed(Pool* p, int n, float* out) {
    #pragma omp parallel for num_threads(p->threads)
    for (int i=0; i<n; ++i) {
        int j=omp_get_thread_num();
        auto m=p->model[i];
        mj_copyData(p->scratch[j], m, p->state[i]);
        mj_forward(m, p->scratch[j]);
        // 调用原输出函数，临时读取副本，不推进随机流也不覆盖积分暖启动。
        std::swap(p->state[i], p->scratch[j]);
        float obs[62], score[24];
        p->emit(i, obs, score, out+80*i);
        std::swap(p->state[i], p->scratch[j]);
    }
}

// 独立时延探针：默认 Actor 目标立即执行，只将增量的启用推迟 k 个子步。
// 只测试首拍边际响应，不替代带随机排队的完整执行器链路。
extern "C" void lag_probe(Pool* p, int n, const float* base, const float* u, float* out) {
    #pragma omp parallel for num_threads(p->threads)
    for (int i=0; i<n; ++i) {
        auto m=p->model[i];
        auto aux=p->scratch[omp_get_thread_num()];
        auto d=mj_makeData(m);
        for (int h=0; h<=4; ++h) {
            for (int a=0; a<24; ++a) {
                auto r=p->rows[i];
                mj_copyData(d,m,p->state[i]);
                for (int k=0; k<4; ++k) {
                    double joints[24];
                    std::copy_n(d->qpos+7,12,joints);
                    std::copy_n(d->qvel+6,12,joints+12);
                    for (int j=0; j<12; ++j) {
                        int b=j%3;
                        float target=base[12*i+j]+(k>=h ? u[12*a+j] : 0.f);
                        double du=std::clamp(-r.obs[30+j]/(kp[b]*sc[b]),-p->comp,p->comp);
                        d->ctrl[j]=q0[j]+sc[b]*(target+du);
                    }
                    mj_step(m,d);
                    r.reader.sample(d,joints,r.packet,false);
                    r.estimator.update(p->nom,aux,r.packet,r.obs);
                }
                double v[3],g[3],inv[4],down[]={0,0,-1};
                mju_negQuat(inv,d->qpos+3);mju_rotVecQuat(v,d->qvel,inv);mju_rotVecQuat(g,down,inv);
                float* y=out+((i*5+h)*24+a)*3;
                y[0]=v[0];y[1]=v[1];y[2]=-mju_dot3(g,d->qvel+3);
            }
        }
        mj_deleteData(d);
    }
}
