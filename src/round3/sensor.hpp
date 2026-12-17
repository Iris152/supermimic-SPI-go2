// Copyright (c) 2026-2027 zh
// 内容：200 Hz 的名义 Go2 无足力传感器估计；PACE IV-C 与附录，arXiv:2611.27061。
// nominal 为独立编译的固定资产。scratch 仅暂存由 packet 重建的名义运动学。
#pragma once
#include <algorithm>
#include <cmath>
#include <type_traits>
#include <mujoco/mujoco.h>

struct Sensor {
    static constexpr double dt = .005;
    static constexpr double alpha = .45;
    static constexpr double imu[3] = {-.02557, 0, .04232};
    // 名义模型在左右 ±0.1、0.9、-1.8 的静态关节角处由 mj_fullM 计算。
    static constexpr double inertia[3] = {.03357173, .03039024, .01632630};
    int frames = 0;
    int sites[4]{};
    double orientation[4]{1}, vel[3]{}, gyro[3]{}, omega_dot[3]{}, specific[3]{};
    double joint_rate[12]{}, joint_acc[12]{}, motor[12]{}, force[4][3]{}, eta[12]{};
    double last_rate[12]{}, last_gyro[3]{};
    double slip = 0;
    double bandwidth = 1.;
    // 离线分解观测器，按关节保存名义偏置与重建接触广义力。
    double bias_torque[12]{}, contact_torque[12]{};

    static double sq(double x) { return x*x; }
    static double unit(double x) { return std::clamp(x, 0., 1.); }
    static void project(double* f) {
        f[2] = std::clamp(f[2], 0., 300.);
        double radial = std::sqrt(sq(f[0])+sq(f[1]));
        if (radial > f[2]) {
            f[0] *= f[2]/radial;
            f[1] *= f[2]/radial;
        }
    }

    // 方程(17)的阻尼奇异值因子 σ/(σ²+0.01²)，用固定维正定系统求解。
    static void invert_force(const double* j, const double* residual, double* f) {
        double normal[9], rhs[3], raw[3];
        mju_mulMatMatT(normal, j, j, 3, 3, 3);
        mju_mulMatVec3(rhs, j, residual);
        normal[0] += .0001;
        normal[4] += .0001;
        normal[8] += .0001;
        mju_cholFactor(normal, 3, 1e-12);
        mju_cholSolve(raw, normal, rhs, 3);
        project(raw);
        for (int i=0; i<3; ++i) f[i] += .35*(raw[i]-f[i]);
        project(f);
    }

    // 仅此接触力估计支路使用滤波后的二阶信息。陀螺积分加低带宽比力校倾。
    void inertial(const double* packet, double* gravity, double* linear_acc) {
        double gain = frames ? alpha : 1.;
        double prior[9], up[3], error[3], corrected[3], rot[9];
        for (int i=0; i<3; ++i) {
            if (frames) omega_dot[i] += alpha*((packet[i]-last_gyro[i])/dt-omega_dot[i]);
            last_gyro[i] = packet[i];
            gyro[i] += (frames ? .88 : 1.)*(packet[i]-gyro[i]);
            specific[i] += gain*(packet[3+i]-specific[i]);
        }
        mju_quat2Mat(prior, orientation);
        mju_copy3(up, specific);
        double g = mju_normalize3(up);
        mju_cross(error, up, prior+6);
        double correction_gain = .12/(1.+sq((g-9.81)/2.));
        for (int i=0; i<3; ++i) corrected[i] = gyro[i] + correction_gain*error[i];
        mju_quatIntegrate(orientation, corrected, dt);
        mju_quat2Mat(rot, orientation);
        for (int i=0; i<3; ++i) gravity[i] = -rot[6+i];
        // 球心外的 IMU：去除安装偏移对应的角加速度项和向心项。
        double tangent[3], rotation_speed[3], centripetal[3], local[3];
        mju_cross(tangent, omega_dot, imu);
        mju_cross(rotation_speed, gyro, imu);
        mju_cross(centripetal, gyro, rotation_speed);
        for (int i=0; i<3; ++i) local[i] = specific[i]-tangent[i]-centripetal[i];
        mju_mulMatVec3(linear_acc, rot, local);
        linear_acc[2] -= 9.81;
    }

    void update(const mjModel* nominal, mjData* scratch, const double* packet, double* out) {
        const double *q = packet+6, *dq = packet+18, *tau = packet+30, *cmd = packet+42;
        double base_acc[3];
        inertial(packet, out+3, base_acc);
        if (!frames) {
            const char* foot_names[] = {"FL", "FR", "RL", "RR"};
            for (int k=0; k<4; ++k) sites[k] = mj_name2id(nominal, mjOBJ_SITE, foot_names[k]);
        }
        for (int j=0; j<12; ++j) {
            if (frames) joint_acc[j] += alpha*((dq[j]-last_rate[j])/dt-joint_acc[j]);
            last_rate[j] = dq[j];
            joint_rate[j] += (frames ? .91 : 1.)*(dq[j]-joint_rate[j]);
            motor[j] += (frames ? alpha : 1.)*(tau[j]-motor[j]);
        }
        // 零平移规范下的名义模型，关节和浮基角运动全部来自传感器。
        mjData* d = scratch;
        mju_zero3(d->qpos);
        mju_copy4(d->qpos+3, orientation);
        mju_copy(d->qpos+7, q, 12);
        mju_zero3(d->qvel);
        mju_copy3(d->qvel+3, gyro);
        mju_copy(d->qvel+6, joint_rate, 12);
        mju_copy3(d->qacc, base_acc);
        mju_copy3(d->qacc+3, omega_dot);
        mju_copy(d->qacc+6, joint_acc, 12);
        mj_kinematics(nominal, d);
        mj_comPos(nominal, d);
        mj_comVel(nominal, d);
        double bias[18], req[18];
        mj_rne(nominal, d, 0, bias);
        mj_rne(nominal, d, 1, req);
        for (int i=0; i<3; ++i) vel[i] += dt*base_acc[i];

        double evidence = 0., load_sum = 0., slip_sum = 0., innovation[3]{};
        double generalized[12];
        for (int k=0; k<4; ++k) {
            int body = nominal->site_bodyid[sites[k]], j = 3*k;
            double point[3], jac[54], local[9], residual[3], speed[3];
            mju_mulMatVec3(point, d->xmat+9*body, nominal->site_pos+3*sites[k]);
            mju_addTo3(point, d->xpos+3*body);
            // 球足最低点的瞬时材料速度，显式纳入滚动项。
            point[2] -= .022;
            mj_jac(nominal, d, jac, nullptr, point, body);
            mju_mulMatVec(speed, jac, d->qvel, 3, 18);
            for (int i=0; i<3; ++i) {
                int v = 6+j+i;
                residual[i] = req[v]+nominal->dof_armature[v]*joint_acc[j+i]-motor[j+i];
                mju_copy3(local+3*i, jac+18*i+6+j);
                speed[i] += vel[i];
            }
            double* f = force[k];
            invert_force(local, residual, f);
            mju_mulMatTVec3(generalized+j, local, f);
            // 切向和法向运动与负载共同判别；接近锥边时衰减。
            double load = unit((f[2]-8.)/22.);
            double edge = unit((std::sqrt(sq(f[0])+sq(f[1]))/(f[2]+1.)-.65)/.32);
            double v2 = sq(speed[0])+sq(speed[1]);
            double no_slip = (1.-.95*edge)/(1.+sq(v2/sq(.22)));
            double weight = load*no_slip/(1.+sq(speed[2]/.30));
            load_sum += load;
            slip_sum += load*(1.-no_slip);
            evidence += weight;
            for (int i=0; i<3; ++i) innovation[i] += weight*speed[i];
        }
        double reliability = unit(evidence/1.45);
        slip += .16*((slip_sum+.001)/(load_sum+.001)-slip);
        for (int i=0; i<3; ++i) vel[i] -= .18*reliability*innovation[i]/(evidence+1e-8);
        double body_vel[3], rot[9];
        mju_quat2Mat(rot, orientation);
        mju_mulMatTVec3(body_vel, rot, vel);
        // 带宽同时进入动量项和一阶滤波极点。输出为关节等效扰动力矩。
        mju_copy(bias_torque,bias+6,12);
        mju_copy(contact_torque,generalized,12);
        for (int j=0; j<12; ++j) {
            double rho = bandwidth*inertia[j%3]*joint_rate[j];
            if (!frames) eta[j] = -rho;
            eta[j] += (1.-std::exp(-bandwidth*dt))*(bias[j+6]-generalized[j]-cmd[j]-rho-eta[j]);
            out[30+j] = eta[j]+rho;
        }
        mju_copy3(out, gyro);
        mju_copy(out+6, q, 12);
        mju_copy(out+18, joint_rate, 12);
        mju_copy(out+42, motor, 12);
        out[54] = body_vel[0];
        out[55] = body_vel[1];
        out[56] = reliability;
        out[57] = slip;
        out[58] = unit(load_sum/1.45);
        mju_copy3(out+59, specific);
        ++frames;
    }
};
static_assert(std::is_trivially_copyable_v<Sensor>);
