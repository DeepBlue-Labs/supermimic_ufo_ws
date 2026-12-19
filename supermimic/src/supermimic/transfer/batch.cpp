// Sim-only, private batch of identical C++ MuJoCo plants. This library never
// connects to DDS. Only immutable model data is shared between rollouts.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
constexpr int kJoints=29, kStride=77;
struct Batch {
    mjModel *m=nullptr;
    int wrist=-1, floor=-1, left=-1, right=-1, workers=1;
    int ctrl[kJoints];
    std::vector<mjData*> data;
    std::vector<unsigned char> armed, failed;
    double kp[kJoints], kd[kJoints], limit[kJoints];
    ~Batch() {
        for (auto *d : data) mj_deleteData(d);
        if (m) mj_deleteModel(m);
    }
    void read(mjData* d, double* dst) const {
        std::copy_n(d->qpos,36,dst);
        std::copy_n(d->qvel,35,dst+36);
    }
    double pad(mjData* d, int i) {
        mj_kinematics(m,d);
        mj_comPos(m,d);
        const double *rot=d->xmat+9*wrist;
        double tip[3];
        for (int k=0;k<3;k++)
            tip[k]=d->xpos[3*wrist+k]+.15*rot[3*k]+.02*rot[3*k+1];
        tip[0]+=.035;
        const double depth=tip[0]-.500, y=tip[1]+.240, z=tip[2]-1.230;
        bool hit=armed[i] && depth>0 && y*y+z*z<=.12*.12;
        armed[i]=depth<=0 || hit;
        double *wrench=d->xfrc_applied+6*wrist;
        std::fill_n(wrench,6,0.);
        if (!hit) return 0.;
        double jac[3*35], lever[3];
        mj_jac(m,d,jac,nullptr,tip,wrist);
        const double load=std::max(0., 1000.*depth+12.*mju_dot(jac,d->qvel,35));
        wrench[0]=-load;
        mju_sub3(lever,tip,d->xipos+3*wrist);
        mju_cross(wrench+3,lever,wrench);
        return load;
    }
};
}

extern "C" void release_worlds(Batch* b) { delete b; }
extern "C" Batch* make_worlds(const char* path, int count, int workers,
        const char** names, const double* gains, char* error) {
    if (mj_version()!=336 || count<1 || count>1024 || workers<1) {
        std::snprintf(error,1024,"Need MuJoCo 3.3.6, valid worker count and batch size"); return nullptr;
    }
    auto *b=new Batch();
    auto reject=[&](const char* msg)->Batch*{
        std::snprintf(error,1024,"%s",msg); delete b; return nullptr;
    };
    b->m=mj_loadXML(path,nullptr,error,1024);
    auto *m=b->m;
    if (!m) {delete b;return nullptr;}
    if(m->nq!=36 || m->nv!=35 || m->nu!=29 || m->jnt_type[0]!=mjJNT_FREE)
        return reject("Expected deployed floating-base G1 29 DOF");
    m->opt.timestep=.002;
    b->workers=workers;
    b->wrist=mj_name2id(m,mjOBJ_BODY,"right_wrist_yaw_link");
    b->floor=mj_name2id(m,mjOBJ_GEOM,"floor");
    b->left=mj_name2id(m,mjOBJ_BODY,"left_ankle_roll_link");
    b->right=mj_name2id(m,mjOBJ_BODY,"right_ankle_roll_link");
    if(std::min({b->wrist,b->floor,b->left,b->right})<0) return reject("Missing G1 body or floor");
    for(int j=0;j<29;j++){
        int id=mj_name2id(m,mjOBJ_JOINT,names[j]);
        if(id<0 || m->jnt_qposadr[id]!=7+j || m->jnt_dofadr[id]!=6+j)
            return reject("Contract does not match deployed joint order");
        int n=0;
        for(int a=0;a<29;a++) if(m->actuator_trnid[2*a]==id){b->ctrl[j]=a;n++;}
        if(n!=1) return reject("Invalid actuator mapping");
        b->kp[j]=gains[j]; b->kd[j]=gains[29+j]; b->limit[j]=gains[58+j];
    }
    for(int i=0;i<count;i++){
        auto *d=mj_makeData(m);
        if(!d) return reject("Failed to initialize a simulation");
        b->data.push_back(d);
    }
    b->armed.resize(count);b->failed.resize(count);
    return b;
}

extern "C" void reset_worlds(Batch *b, int n, const double *entries, double *out) {
    #pragma omp parallel for schedule(static) num_threads(b->workers)
    for(int i=0;i<n;i++){
        auto *d=b->data[i];
        mj_resetData(b->m,d);
        std::copy_n(entries+100*i,36,d->qpos);
        std::copy_n(entries+100*i+36,35,d->qvel);
        b->armed[i]=b->failed[i]=0;
        auto *dst=out+kStride*i;
        std::fill_n(dst,kStride,0.);
        b->read(d,dst);
    }
}

// Layout: qpos[36], qvel[35], peak_N, minimum_z, maximum_tilt, nonfoot,
// stopped, elapsed loaded seconds. A velocity change affects the NEXT step.
extern "C" void advance_worlds(Batch *b, int n, const double *targets,
                               const double *delta, double *out) {
    #pragma omp parallel for schedule(static) num_threads(b->workers)
    for(int i=0;i<n;i++){
        double *dst=out+i*kStride;
        dst[71]=dst[76]=0.;
        if(b->failed[i]) continue;
        auto *d=b->data[i];auto *m=b->m;
        dst[72]=1e3;dst[73]=dst[74]=0.;
        for(int t=0;t<10;t++){
            const double load=b->pad(d,i);
            dst[71]=std::max(dst[71],load);
            if(load>0.)dst[76]+=.002;
            for(int j=0;j<29;j++){
                const double u=b->kp[j]*(targets[i*29+j]-d->qpos[7+j])-b->kd[j]*d->qvel[6+j];
                d->ctrl[b->ctrl[j]]=std::clamp(u,-b->limit[j],b->limit[j]);
            }
            mj_step(m,d);
            for (int j=0;j<d->ncon;j++){
                const auto &c=d->contact[j];
                if(c.dist>0. || c.exclude) continue;
                const int a=c.geom[0], v=c.geom[1];
                const int g=a==b->floor?v:v==b->floor?a:-1;
                if(g>=0 && m->geom_bodyid[g]!=b->left && m->geom_bodyid[g]!=b->right) dst[74]=1.;
            }
            const double *q=d->qpos;
            dst[72]=std::min(dst[72],q[2]);
            dst[73]=std::max(dst[73],std::acos(std::clamp(1.-2.*(q[4]*q[4]+q[5]*q[5]),-1.,1.)));
        }
        if(delta){d->qvel[0]+=delta[2*i];d->qvel[1]+=delta[2*i+1];}
        b->read(d,dst);
        if(dst[72]<.48 || dst[73]>.65 || dst[74]>0. || d->warning[mjWARN_BADQACC].number){
            b->failed[i]=1;
            dst[75]=1.;
        }
    }
}
