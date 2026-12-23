from util.registry import Registry
TRAINER = Registry('Trainer')

from . import mcdd_trainer


def get_trainer(cfg):
	return TRAINER.get_module(cfg.trainer.name)(cfg)
