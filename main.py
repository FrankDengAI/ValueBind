"""
Main training script for ValueBind.

Usage:
    python main.py --config config.yaml --data_dir ./data --output_dir ./outputs
"""

import argparse
import os
import sys
import torch

from valuebind.models.valuebind import ValueBind, get_default_config
from valuebind.data.dataset import ValueBindDataModule
from valuebind.training.trainer import ValueBindTrainer, TrainingConfig
from valuebind.evaluation.evaluator import ValueBindEvaluator
from valuebind.utils.config import Config, save_config, load_config
from valuebind.utils.device_utils import set_seed, get_device
from valuebind.utils.logging_utils import setup_logger, create_experiment_dirs


def parse_args():
    parser = argparse.ArgumentParser(description="Train ValueBind model")

    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to configuration file"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="./data",
        help="Directory containing data files"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./outputs",
        help="Directory for outputs and checkpoints"
    )
    parser.add_argument(
        "--experiment_name",
        type=str,
        default="valuebind_experiment",
        help="Name of the experiment"
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=50,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=256,
        help="Batch size for training"
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=3e-4,
        help="Learning rate"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (cuda or cpu)"
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from"
    )

    return parser.parse_args()


def create_default_config(args) -> Config:
    config = Config()
    config.experiment_name = args.experiment_name
    config.seed = args.seed
    config.output_dir = args.output_dir

    config.training.num_epochs = args.num_epochs
    config.training.batch_size = args.batch_size
    config.training.learning_rate = args.learning_rate
    config.training.output_dir = os.path.join(args.output_dir, args.experiment_name)

    config.data.data_dir = args.data_dir
    config.data.train_csv = os.path.join(args.data_dir, "train.csv")
    config.data.val_csv = os.path.join(args.data_dir, "val.csv")
    config.data.test_csv = os.path.join(args.data_dir, "test.csv")

    return config


def main():
    args = parse_args()

    set_seed(args.seed)

    device = get_device(args.device)
    print(f"Using device: {device}")

    if args.config:
        config = load_config(args.config)
    else:
        config = create_default_config(args)

    dirs = create_experiment_dirs(config.output_dir, config.experiment_name)
    log_file = os.path.join(dirs["logs"], "training.log")
    logger = setup_logger("valuebind", log_file=log_file)

    logger.info(f"Experiment: {config.experiment_name}")
    logger.info(f"Output directory: {config.output_dir}")

    save_config(config, os.path.join(dirs["logs"], "config.yaml"))

    logger.info("Initializing data module...")
    data_module = ValueBindDataModule(
        train_path=config.data.train_csv,
        val_path=config.data.val_csv,
        test_path=config.data.test_csv,
        batch_size=config.training.batch_size,
        num_workers=config.data.num_workers,
        max_length=config.text_encoder.max_length,
        num_numeric_features=config.numeric_encoder.input_dim
    )
    data_module.setup()

    logger.info(f"Train samples: {len(data_module.train_dataset) if data_module.train_dataset else 0}")
    logger.info(f"Val samples: {len(data_module.val_dataset) if data_module.val_dataset else 0}")

    logger.info("Initializing model...")
    model_cfg = get_default_config()
    model_cfg.numeric_encoder.input_dim = config.numeric_encoder.input_dim
    model_cfg.text_encoder.max_length = config.text_encoder.max_length
    model = ValueBind(model_cfg)

    if args.resume:
        logger.info(f"Resuming from checkpoint: {args.resume}")
        trainer = ValueBindTrainer(
            model=model,
            train_loader=data_module.train_dataloader(),
            val_loader=data_module.val_dataloader(),
            config=config.training,
            device=device,
            logger=logger
        )
        trainer.load_checkpoint(args.resume)
    else:
        trainer = ValueBindTrainer(
            model=model,
            train_loader=data_module.train_dataloader(),
            val_loader=data_module.val_dataloader(),
            config=config.training,
            device=device,
            logger=logger
        )

    logger.info("Starting training...")
    history = trainer.train()

    logger.info("Training completed. Evaluating on test set...")
    if data_module.test_dataset:
        evaluator = ValueBindEvaluator(model=model, device=device)
        test_metrics = evaluator.evaluate(data_module.test_dataloader())
        pm = test_metrics.get("price", {})
        logger.info(f"Test MAE: {pm.get('mae', float('nan')):.4f}")
        logger.info(f"Test RMSE: {pm.get('rmse', float('nan')):.4f}")
        logger.info(f"Test MAPE (%): {pm.get('mape', float('nan')):.2f}")

    logger.info("Saving final model...")
    final_path = os.path.join(dirs["checkpoint"], "final_model.pt")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": model.config,
        },
        final_path,
    )
    logger.info("Wrote %s", final_path)

    logger.info("All done!")


if __name__ == "__main__":
    main()
