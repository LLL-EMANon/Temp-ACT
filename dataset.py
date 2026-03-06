import bisect
import os
# from pipes import stepkinds

import h5py
import torch
from torch.utils.data import Dataset
from tqdm import tqdm


class RobotDataset(Dataset):
    def __init__(self, path, cam_names, chunk_size=100, preload_ratio=0.5):
        self.file_list = self.get_file_list(path)
        self.path = path
        self.cam_names = cam_names
        self.chunk_size = chunk_size
        self.preload_count = int(len(self.file_list) * preload_ratio)
        self.length, self.begins = self.calculate_length()

        # 预加载部分数据
        self.preload_pos = []
        self.preload_images = []

        for file_idx in tqdm(range(self.preload_count), desc="Preload dataset", unit="file"):
            preload_idx = self.get_preload_idx(file_idx)
            if preload_idx is not None:
                pos, images = self.read_data(preload_idx)
                self.preload_pos.append(pos)
                self.preload_images.append(images)
            else:
                self.preload_pos.append(None)
                self.preload_images.append(None)

    @staticmethod
    def get_file_list(path):
        file_list = []
        for root, _, files in os.walk(path):
            for file in files:
                if file.lower().endswith(('.h5', '.hdf5')):
                    file_list.append(os.path.join(root, file))
        file_list.sort()
        return file_list

    def get_preload_idx(self, file_idx):
        if file_idx < self.preload_count:
            return file_idx
        else:
            return None

    def calculate_length(self):
        overall_length = 0
        begins = []
        for file in self.file_list:
            with h5py.File(file, 'r') as f:
                data_length = f['observations/qpos'].shape[0] - 2
                begins.append(overall_length)
                overall_length += data_length
        return overall_length, begins

    def read_data(self, idx, to_torch=True):
        # 获取指定范围的文件
        batch_files = self.file_list[idx]

        # 读取数据
        images = [[] for _ in self.cam_names]
        with h5py.File(batch_files, 'r') as f:
            # Append qpos data
            pos = f['observations/qpos'][:]

            # Append camera images
            for i, cam_name in enumerate(self.cam_names):
                cam_data = f['observations/images/' + cam_name][:]
                if to_torch:
                    images[i] = torch.tensor(cam_data, dtype=torch.float32)
                else:
                    images[i] = cam_data

        if to_torch:
            pos = torch.tensor(pos, dtype=torch.float32)
            images = torch.stack(images, dim=1)
        return pos, images

    def calculate_idxs(self, idx, file_idx, file_length):
        step_idx = idx - self.begins[file_idx]
        begin_idx = max(0, step_idx - self.chunk_size + 1)
        end_idx = min(step_idx + self.chunk_size + 1, file_length)
        return step_idx, begin_idx, end_idx

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        file_idx = bisect.bisect_right(self.begins, idx) - 1

        # 读取数据
        preload_idx = self.get_preload_idx(file_idx)
        if preload_idx is not None:
            # 如果预加载数据存在，则直接使用预加载的数据
            pos = self.preload_pos[preload_idx]
            images = self.preload_images[preload_idx]

            # 计算数据在当前文件中的起始和结束索引
            step_idx, begin_idx, end_idx = self.calculate_idxs(idx, file_idx, pos.shape[0])

            # 从pos中获取关节位置和动作
            joints = pos[begin_idx:step_idx + 1].detach()
            actions = pos[step_idx + 1:end_idx].detach()
            cams = images[step_idx].permute(0, 3, 1, 2).contiguous().detach()

        else:
            # 如果预加载数据不存在，则从文件中读取数据
            pos, images = self.read_data(file_idx, False)

            # 计算数据在当前文件中的起始和结束索引
            step_idx, begin_idx, end_idx = self.calculate_idxs(idx, file_idx, pos.shape[0])

            # 从pos中获取关节位置和动作
            joints = pos[begin_idx:step_idx + 1]
            images = [img[step_idx] for img in images]
            actions = pos[step_idx + 1:end_idx]

            # 转换为torch张量
            joints = torch.tensor(joints, dtype=torch.float32)
            actions = torch.tensor(actions, dtype=torch.float32)
            cams = [torch.tensor(img, dtype=torch.float32) for img in images]
            cams = torch.stack(cams, dim=0).permute(0, 3, 1, 2).contiguous()

        # 填充joint
        joint_length = step_idx - begin_idx
        if joint_length < self.chunk_size:
            pad_length = self.chunk_size - joint_length
            pad_value = torch.ones(pad_length, joints.shape[1]) * joints[0]
            joints = torch.cat([pad_value, joints], dim=0)

        # 填充action
        chunk_length = end_idx - (step_idx + 1)
        if chunk_length < self.chunk_size:
            pad_length = self.chunk_size - chunk_length
            pad_value = torch.ones(pad_length, actions.shape[1]) * actions[-1]
            actions = torch.cat([actions, pad_value], dim=0)

        return joints, actions, cams
