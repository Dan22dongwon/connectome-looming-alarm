# D437 CPU 검증 - 실행: CUDA_VISIBLE_DEVICES= env -u PYTHONPATH ~/miniforge3/envs/isaac_env/bin/python scripts/d437_cpu_limit_check.py
"""Newton SolverMuJoCo(CPU MuJoCo) - 런타임 effort 한계 변경이 jnt_actfrcrange로 가서 PD 힘을 자르는지."""
import numpy as np, warp as wp, newton
wp.config.quiet=True
from newton.solvers import SolverMuJoCo
def build():
    b=newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=-9.81)
    link=b.add_link(xform=wp.transform((0.5,0,1.0),wp.quat_identity()), mass=2.0)
    b.add_shape_box(link,hx=0.5,hy=0.05,hz=0.05, cfg=newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False))
    j=b.add_joint_revolute(parent=-1, child=link, axis=(0,1,0), parent_xform=wp.transform((0,0,1.0),wp.quat_identity()),
        child_xform=wp.transform((-0.5,0,0),wp.quat_identity()), target_ke=2000.0, target_kd=20.0, effort_limit=300.0, armature=0.01)
    b.add_articulation([j])
    return b.finalize(device="cpu")
res={}
for lim in (300.0, 5.0):
    m=build()
    s=SolverMuJoCo(m, use_mujoco_cpu=True, integrator="implicitfast")
    # 런타임 변경 (Isaac Lab write_joint_effort_limit와 같은 길: model 배열 수정 + notify)
    el=m.joint_effort_limit.numpy(); el[:]=lim; m.joint_effort_limit.assign(el)
    s.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
    s0,s1=m.state(),m.state(); c=m.control()
    tq=c.joint_target_pos.numpy() if hasattr(c,'joint_target_pos') else None
    dt=0.000625; qf=[]
    for k in range(4000):
        s0.clear_forces(); s.step(s0,s1,c,None,dt); s0,s1=s1,s0
        qf.append(float(s.mj_data.qfrc_actuator[0]))
    # 수평 막대 유지에 필요한 토크 = m g L/2 = 2*9.81*0.5 = 9.81 N·m
    res[lim]={"jnt_actfrcrange":s.mj_model.jnt_actfrcrange[0].tolist(),"jnt_actfrclimited":int(s.mj_model.jnt_actfrclimited[0]),
              "final_q_rad":float(s0.joint_q.numpy()[0]),"max_abs_qfrc_actuator":max(abs(x) for x in qf),"final_qfrc":qf[-1]}
print(res)
