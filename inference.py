import os

import numpy as np
import torch
from isaacsim import SimulationApp

from model import ACT

# 启动模拟器
simulation_app = SimulationApp({"headless": False})

# === Isaac Sim Imports ===
from isaacsim.core.api import World
from isaacsim.core.api.robots import Robot
from isaacsim.core.api.objects import FixedCuboid

from isaacsim.core.prims import RigidPrim
from isaacsim.core.prims import Articulation

from isaacsim.core.utils.types import ArticulationAction
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.prims import get_prim_at_path
from isaacsim.core.utils.viewports import set_camera_view

from isaacsim.robot_motion.motion_generation import LulaKinematicsSolver
from isaacsim.robot_motion.motion_generation import ArticulationKinematicsSolver

from isaacsim.sensors.camera import Camera
from pxr import UsdGeom, Usd

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def init_world():
    world = World(stage_units_in_meters=1.0)
    return world


def load_robot(world, robot_usd_path, robot_prim_path, robot_name):
    add_reference_to_stage(usd_path=robot_usd_path, prim_path=robot_prim_path)
    robot = Robot(prim_path=robot_prim_path, name=robot_name)
    robot_articulation = Articulation(prim_paths_expr=robot_prim_path, name=robot_name)
    world.scene.add(robot)
    return robot, robot_articulation


def run_simulation(world, robot, model, chunk_size, cube_prim_path):
    camera_r = Camera(
        prim_path="/World/biped_s48/zarm_r7_link/Camera_r",
        name="Camera_r",
        resolution=(640, 480),
    )
    camera_high = Camera(
        prim_path="/World/Camera",
        name="Camera",
        resolution=(640, 480),
    )

    camera_r.initialize()
    camera_high.initialize()

    for i in range(100):
        # 在0.1到-0.1之间产生随机数
        random_x = np.random.uniform(-0.1, 0.1)
        random_y = np.random.uniform(-0.1, 0.1)

        # === 创建方块 ===
        prims = RigidPrim(prim_paths_expr=cube_prim_path, name="cube")
        positions, orientations = prims.get_world_poses()
        # positions[0] = [positions[0][0] + random_x, positions[0][1] + random_y, positions[0][2]]
        prims.set_world_poses(positions, orientations)

        chunks = []
        joints_chunk = []
        world.step(render=True)

        for i in range(1500):
            # 获取相机图像
            img_r = camera_r.get_rgb()
            img_out = camera_high.get_rgb()

            # 获取机器人关节位置
            joints = robot.get_joint_positions()
            if img_out is not None:
                img_out_torch = torch.tensor(img_out).permute(2, 0, 1).unsqueeze(0).unsqueeze(0).to(torch.float32)
                img_out_torch = img_out_torch.to(device)

                joints_torch = torch.tensor(joints).unsqueeze(0).unsqueeze(0)
                joints_chunk.append(joints_torch)
                joints_chunk_torch = torch.cat(joints_chunk, dim=1).to(torch.float32).to(device)

                _, seq_len, dof = joints_chunk_torch.shape
                if seq_len < chunk_size:
                    padding = torch.ones([1, chunk_size - seq_len, dof], device=device) * joints_chunk_torch[0][0]
                    joints_chunk_torch = torch.cat([padding, joints_chunk_torch], dim=1)
                elif seq_len > chunk_size:
                    joints_chunk_torch = joints_chunk_torch[:, -chunk_size:, :]

                # 进行模型推理
                with torch.no_grad():
                    actions, _, _ = model(joints_chunk_torch, None, img_out_torch)

                chunk = actions[0].cpu().detach().numpy()
                chunks.append(chunk)

                actions = actions[0][0:5].cpu().detach().numpy()
                action = actions.mean(axis=0)
                action = ArticulationAction(joint_positions=action)
                robot.apply_action(action)

                world.step(render=True)


def main():
    # === 路径配置 ===
    root_path = os.path.abspath(os.path.dirname(__file__))
    root_path = root_path.replace("\\", "/")
    robot_usd_path = root_path + "/usd/blank_fixturing.usd"

    # === 机器人和障碍物的路径和名称 ===
    robot_prim_path = "/World"
    cube_prim_path = "/World/Cubes/Cube_00"
    robot_name = "biped_s48"

    # === 加载模型检查点 ===
    ckpt_path = "checkpoints/best.pt"

    # === 初始化与构建场景 ===
    world = init_world()
    robot, robot_articulation = load_robot(world, robot_usd_path, robot_prim_path, robot_name)
    set_camera_view(eye=[-1.1, -1.3, 2.5], target=[0.00, 0.00, 1.00], camera_prim_path="/OmniverseKit_Persp")
    world.reset()

    # === 加载ACT模型 ===
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    args = checkpoint["args"]
    model = ACT(
        dof=args["dof"],
        d_model=args["d_model"],
        d_latent=args["d_latent"],
        num_layers=args["num_layers"],
        num_heads=args["num_heads"],
        num_chunks=args["chunk_size"],
        num_cam=args["num_cam"],
        input_channel=args["input_channel"],
        backbone_pretrained=args["backbone_pretrained"],
        learnable_lowpass=args.get("learnable_lowpass", False),
        lowpass_init=args.get("lowpass_init", 0.25),
        lowpass_sharpness=args.get("lowpass_sharpness", 10.0)
    )

    # === 加载模型参数 ===
    model.load_state_dict(checkpoint["model"])
    model = model.to(device)
    model.eval()

    # === 开始推理 ===
    run_simulation(world, robot, model, args["chunk_size"], cube_prim_path)

    # === 退出模拟 ===
    simulation_app.close()


if __name__ == "__main__":
    main()
