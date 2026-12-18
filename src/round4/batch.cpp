// Copyright (c) 2026-2027 zh
// 分离第四轮的逐电机、逐足及机身外力干预，保留第三轮的传感时序、滤波状态与分叉。
#include <mujoco/mujoco.h>
#include <cmath>
#include <array>
#include <algorithm>
#include <vector>
#include <random>
#include <omp.h>
#include "../round3/sensor.hpp"
namespace {
constexpr double q0[12]={.1,.9,-1.8,-.1,.9,-1.8,.1,.9,-1.8,-.1,.9,-1.8};
constexpr double kp[3]={20,20,40}, kd[3]={1,1,2}, sc[3]={.25,.5,.5}, lim[3]={23.7,23.7,45.43};
struct Readout {
    std::mt19937 gen;
    std::normal_distribution<double> normal;
    double bias[42]{}, previous[54]{}, scale=1;
    int stale=0;
    bool fresh=false;
    void start(unsigned seed, double level) {
        gen.seed(seed); scale=level;
        for(int j=0;j<42;j++)
            bias[j]=level*normal(gen)*(j<3?.002:j<6?.04:j<18?.001:j<30?.01:.07);
    }
    // 在积分开始前锁存编码器，积分结束读取同一物理子步的 IMU 与电机侧等效输出。
    // t 时刻到达 t-5ms 的采样，短丢包时保持上次完整包，所有对照随机流等长。
    void sample(const mjData* d, const double* joints, double* p, bool init) {
        for(int j=0;j<42;j++){
            double raw=j<3?d->sensordata[j]:j<6?d->sensordata[j+3]:j<30?joints[j-6]:d->actuator_force[j-30];
            double sd=j<3?.008:j<6?.18:j<18?.0008:j<30?.045:.18;
            p[j]=raw+bias[j]+scale*sd*normal(gen);
        }
        for(int j=0;j<12;j++)
            p[j+42]=kp[j%3]*(d->ctrl[j]-p[j+6])-kd[j%3]*p[j+18];
        if(!init && std::generate_canonical<double,32>(gen)<.0015*scale) stale=2;
        fresh = stale==0;
        if(!fresh){std::copy_n(previous,54,p);--stale;}
        else std::copy_n(p,54,previous);
    }
};
struct Row {
    Readout reader;
    Sensor estimator{};
    double obs[62]{}, packet[54]{};
    // 质量与载荷平面坐标、十二电机能力比、四足切向摩擦。时变外力直接写入 mjData。
    float spec[19]={-1};
    // 每拍四个已完成的子步。只保留电机指令重建、测量反馈、法向力估计。
    float telemetry[4][28]{};
    unsigned char fresh[4]{};
    // 仅离线核验。关节目标、积分前理想请求力矩、理想执行值及补偿。
    float audit[4][48]{};
    double effort2=0, peak=0, duty=0;
};
struct Pool {
    int threads, count, base, payload, feet[4];
    const mjModel* nom;
    std::vector<mjModel*> model;
    std::vector<mjData*> state,scratch;
    std::vector<Row> rows;
    double comp, bandwidth;
    Pool(const mjModel* m,int n,int t,double cap,double bw):
        threads(t),count(n),nom(m),model(n),state(n),scratch(t),rows(n),comp(cap),bandwidth(bw) {
        base=mj_name2id(m,mjOBJ_BODY,"base");
        payload=mj_name2id(m,mjOBJ_BODY,"cargo");
        const char* names[]={"FL_foot_collision","FR_foot_collision","RL_foot_collision","RR_foot_collision"};
        for(int i=0;i<4;i++) feet[i]=mj_name2id(m,mjOBJ_GEOM,names[i]);
        for(auto& a:scratch) a=mj_makeData(m);
        #pragma omp parallel for num_threads(t)
        for(int i=0;i<n;i++){model[i]=mj_copyModel(nullptr,m);state[i]=mj_makeData(m);}
    }
    ~Pool(){
        for(auto m:model)mj_deleteModel(m);
        for(auto d:state)mj_deleteData(d);
        for(auto d:scratch)mj_deleteData(d);
    }
    // 固定焊接负载具有有限尺寸惯量。mj_setConst 仅改变独立工作空间，运行中的 mjData 保留。
    void change(int i,const float* s,mjData* tmp){
        auto m=model[i]; auto& r=rows[i];
        if(std::equal(s,s+19,r.spec)) return;
        std::copy_n(s,19,r.spec);
        double mass=std::max(1e-6,double(s[0]));
        m->body_mass[payload]=mass;
        m->body_pos[3*payload]=s[1];m->body_pos[3*payload+1]=s[2];
        for(int j=0;j<3;j++) m->body_inertia[3*payload+j]=mass*(j==0?.0052:j==1?.0116:.0136)/3;
        // 换腿或恢复能力时必须连同原先受限关节一并复原。
        for(int j=0;j<12;j++){
            double cap = lim[j%3]*s[3+j];
            m->actuator_forcerange[2*j]=-cap;
            m->actuator_forcerange[2*j+1]=cap;
        }
        for(int j=0;j<4;j++) m->geom_friction[3*feet[j]]=s[15+j];
        mj_setConst(m,tmp);
    }
    void emit(int i,float* obs,float* score,float* phys) {
        auto d=state[i];auto& r=rows[i];
        std::copy_n(r.obs,62,obs);
        double v[3],g[3],inv[4],down[]={0,0,-1};
        mju_negQuat(inv,d->qpos+3);mju_rotVecQuat(v,d->qvel,inv);mju_rotVecQuat(g,down,inv);
        score[0]=v[0];score[1]=v[1];score[2]=-mju_dot3(g,d->qvel+3);
        score[3]=g[0];score[4]=g[1];std::copy_n(d->actuator_force,12,score+5);
        score[17]=r.effort2/48;score[18]=r.peak;score[19]=r.duty/48;
        score[20]=(g[2]>-.5 || d->qpos[2]<.14);
        score[21]=d->qpos[2];score[22]=g[2];score[23]=r.reader.stale;
        if(!phys) return;
        std::fill_n(phys,80,0);std::copy_n(d->sensordata+12,3,phys+73);std::copy_n(d->qpos,19,phys);std::copy_n(d->qvel,18,phys+19);
        std::copy_n(d->qacc+6,12,phys+37);std::copy_n(d->actuator_force,12,phys+49);
        for(int k=0;k<d->ncon;k++) {
            auto& c=d->contact[k];double f[6],w[3];mj_contactForce(model[i],d,k,f);mju_mulMatTVec3(w,c.frame,f);
            for(int l=0;l<4;l++) for(int p=0;p<2;p++) if(c.geom[p]==feet[l])
                for(int a=0;a<3;a++)phys[61+3*l+a]+=(2*p-1)*w[a];
        }
    }
};
}
extern "C" {
Pool* make_pool(const mjModel* m,int n,int threads,double cap,double bw){
    return new Pool(m,n,threads,cap,bw);
}
void free_pool(Pool* p){delete p;}
void branch_rows(Pool* p,int n,const int* src,const int* dst){
    #pragma omp parallel for num_threads(p->threads)
    for(int k=0;k<n;k++){
        int i=src[k],j=dst[k];
        if(i==j)continue;
        p->change(j,p->rows[i].spec,p->scratch[omp_get_thread_num()]);
        mj_copyData(p->state[j],p->model[j],p->state[i]);p->rows[j]=p->rows[i];
    }
}
void advance(Pool* p,int n,const float* specs,const float* actions,const int* seeds,float scale,
             float* obs,float* score,float* phys) {
    #pragma omp parallel for num_threads(p->threads) schedule(static)
    for(int i=0;i<n;i++){
        mjData* tmp=p->scratch[omp_get_thread_num()];
        auto m=p->model[i];auto d=p->state[i];auto& r=p->rows[i];
        if(seeds)r=Row{};
        auto s=specs+25*i;
        p->change(i,s,tmp);
        if(seeds) mj_resetData(m,d);
        // 世界系牛顿、牛顿米，施于基座惯性质心。每拍覆盖六列，四个物理子步恒定。
        std::copy_n(s+19,6,d->xfrc_applied+6*p->base);
        if(seeds){
            d->qpos[2]=.29;
            std::copy_n(q0,12,d->qpos+7);std::copy_n(q0,12,d->ctrl);
            r.estimator.bandwidth=p->bandwidth;
            r.reader.start(seeds[i],scale);mj_forward(m,d);
        }
        r.effort2=r.peak=r.duty=0;
        for(int k=0;k<(seeds?1:4);k++){
            double joints[24];
            std::copy_n(d->qpos+7,12,joints);std::copy_n(d->qvel+6,12,joints+12);
            for(int j=0;j<12;j++){
                int a=j%3;
                double du=std::clamp(-r.obs[30+j]/(kp[a]*sc[a]),-p->comp,p->comp);
                if(!seeds){
                    d->ctrl[j]=q0[j]+sc[a]*(actions[12*i+j]+du);
                    r.audit[k][j]=d->ctrl[j];
                    r.audit[k][12+j]=kp[a]*(d->ctrl[j]-joints[j])-kd[a]*joints[j+12];
                    r.audit[k][36+j]=du;
                }
            }
            if(!seeds)mj_step(m,d);
            r.reader.sample(d,joints,r.packet,seeds!=nullptr);
            r.estimator.update(p->nom,tmp,r.packet,r.obs);
            if(!seeds){
                std::copy_n(d->actuator_force,12,r.audit[k]+24);
                r.fresh[k]=r.reader.fresh;
                auto* tele=r.telemetry[k];
                std::copy_n(r.packet+42,12,tele);
                std::copy_n(r.packet+30,12,tele+12);
                for(int l=0;l<4;l++) tele[24+l]=r.estimator.force[l][2];
            }
            for(int j=0;j<12;j++){
                double v=std::abs(d->actuator_force[j]);r.effort2+=v*v;
                r.duty+=v>=m->actuator_forcerange[2*j+1]-1e-3;r.peak=std::max(r.peak,v);
            }
        }
        p->emit(i,obs+62*i,score+24*i,phys?phys+80*i:nullptr);
    }
}
void read_fresh(const Pool* p,int n,unsigned char* out){
    for(int i=0;i<n;i++) std::copy_n(p->rows[i].fresh,4,out+4*i);
}
void read_actuation(const Pool* p,int n,float* out){
    for(int i=0;i<n;i++)
        for(int k=0;k<4;k++) std::copy_n(p->rows[i].audit[k],48,out+(4*i+k)*48);
}
void read_telemetry(const Pool* p,int n,float* out){
    for(int i=0;i<n;i++)
        for(int k=0;k<4;k++) std::copy_n(p->rows[i].telemetry[k],28,out+(4*i+k)*28);
}
// 仅用于离线诊断，返回本拍末子步名义模型分解量及物理干预核对量。
void diagnostics(const Pool* p,int n,float* out){
    for(int i=0;i<n;i++){
        const auto& s=p->rows[i].estimator;
        const auto* d=p->state[i];
        const auto* m=p->model[i];
        float* v=out+i*52;
        for(int j=0;j<4;j++) std::copy_n(s.force[j],3,v+3*j);
        std::copy_n(s.contact_torque,12,v+12);
        std::copy_n(s.bias_torque,12,v+24);
        for(int j=0;j<12;j++) v[36+j]=m->actuator_forcerange[2*j+1];
        std::fill_n(v+48,4,0.f);
        for(int k=0;k<d->ncon;k++)
            for(int l=0;l<4;l++)
                if(d->contact[k].geom[0]==p->feet[l] || d->contact[k].geom[1]==p->feet[l])
                    v[48+l]=d->contact[k].friction[0];
    }
}
void replay_sensor(const mjModel* m,int n,const double* packets,double* out){
    auto tmp=mj_makeData(m);Sensor s{};
    for(int i=0;i<n;i++)s.update(m,tmp,packets+54*i,out+62*i);
    mj_deleteData(tmp);
}
}
