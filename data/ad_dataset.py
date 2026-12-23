import json
import random
import warnings

import numpy as np
import torch.utils.data as data
from PIL import Image
from util.data import get_img_loader
from data import DATA

warnings.filterwarnings("ignore", "(Possibly )?corrupt EXIF data", UserWarning)


@DATA.register_module
class DefaultAD(data.Dataset):
	def __init__(self, cfg, train=True, transform=None, target_transform=None):
		self.root = cfg.data.root
		self.train = train
		self.transform = transform
		self.target_transform = target_transform

		self.loader = get_img_loader(cfg.data.loader_type)
		self.loader_target = get_img_loader(cfg.data.loader_type_target)

		self.data_all = []
		name = self.root.split('/')[-1]
		if name in ['mvtec', 'visa']:
			meta_info = json.load(open(f'{self.root}/{cfg.data.meta}', 'r'))
			meta_info = meta_info['train' if self.train else 'test']
			self.cls_names = cfg.data.cls_names
			if not isinstance(self.cls_names, list):
				self.cls_names = [self.cls_names]
			self.cls_names = list(meta_info.keys()) if len(self.cls_names) == 0 else self.cls_names
		else:
			raise ValueError('MCDD supports data roots ending in mvtec or visa')

		for cls_name in self.cls_names:
			self.data_all.extend(meta_info[cls_name])
		random.shuffle(self.data_all) if self.train else None
		self.length = len(self.data_all)

	def __len__(self):
		return self.length

	def __getitem__(self, index):
		data = self.data_all[index]
		img_path, mask_path, cls_name, specie_name, anomaly = data['img_path'], data['mask_path'], data['cls_name'], data['specie_name'], data['anomaly']
		img_path = f'{self.root}/{img_path}'
		img = self.loader(img_path)
		if anomaly == 0:
			img_mask = Image.fromarray(np.zeros((img.size[0], img.size[1])), mode='L')
		else:
			img_mask = np.array(self.loader_target(f'{self.root}/{mask_path}')) > 0
			img_mask = Image.fromarray(img_mask.astype(np.uint8) * 255, mode='L')
		img = self.transform(img) if self.transform is not None else img
		img_mask = self.target_transform(img_mask) if self.target_transform is not None and img_mask is not None else img_mask
		img_mask = [] if img_mask is None else img_mask
		return {'img': img, 'img_mask': img_mask, 'cls_name': cls_name, 'anomaly': anomaly, 'img_path': img_path}
