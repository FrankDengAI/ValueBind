"""
Inference script for ValueBind.

Usage:
    python inference.py --checkpoint ./outputs/best_model.pt --input ./sample_data.csv
"""

import argparse
import torch
import pandas as pd

from valuebind.models.valuebind import load_pretrained_checkpoint, get_default_config
from valuebind.evaluation.explainer import FactorExplainer
from valuebind.utils.device_utils import get_device


def parse_args():
    parser = argparse.ArgumentParser(description="Run inference with ValueBind")

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to configuration file"
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to input CSV file"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="predictions.csv",
        help="Path to save predictions"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (cuda or cpu)"
    )

    return parser.parse_args()


def run_inference(model, data_loader, device, explainer):
    model.eval()
    model.to(device)

    all_predictions = []
    all_explanations = []

    with torch.no_grad():
        for batch in data_loader:
            images = batch.get('images').to(device)
            input_ids = batch.get('input_ids').to(device)
            attention_mask = batch.get('attention_mask').to(device)
            numeric_features = batch.get('numeric_features').to(device)

            outputs = model.predict(
                images=images,
                input_ids=input_ids,
                attention_mask=attention_mask,
                numeric_features=numeric_features
            )

            for i in range(len(outputs['price_prediction'])):
                prediction = outputs['price_prediction'][i].item()
                all_predictions.append(prediction)

                explanation = explainer.explain_prediction(
                    factor_scores={k: v[i] for k, v in outputs['factor_scores'].items()},
                    component_grades={k: v[i] for k, v in outputs['component_grades'].items()} if outputs['component_grades'] else None,
                    confidences={k: v[i] for k, v in outputs['confidences'].items()} if outputs['confidences'] else None,
                    price_prediction=prediction
                )
                all_explanations.append(explanation.natural_language_explanation)

    return all_predictions, all_explanations


def main():
    args = parse_args()

    device = get_device(args.device)
    print(f"Using device: {device}")

    print("Loading model...")
    model, _meta = load_pretrained_checkpoint(args.checkpoint, device=device, strict=True)
    model.to(device)
    print(f"Model loaded from {args.checkpoint}")

    explainer = FactorExplainer(model)

    from valuebind.data.dataset import ValueBindDataset
    from valuebind.utils.config import load_config

    mc = model.config
    max_len = mc.text_encoder.max_length
    num_num = mc.numeric_encoder.input_dim
    if args.config:
        tcfg = load_config(args.config)
        max_len = tcfg.text_encoder.max_length
        num_num = tcfg.numeric_encoder.input_dim

    dataset = ValueBindDataset(
        data_path=args.input,
        max_length=max_len,
        num_numeric_features=num_num,
    )

    from torch.utils.data import DataLoader
    data_loader = DataLoader(dataset, batch_size=32, shuffle=False)

    print("Running inference...")
    predictions, explanations = run_inference(model, data_loader, device, explainer)

    results_df = pd.DataFrame({
        'predicted_price': predictions,
        'explanation': explanations
    })

    results_df.to_csv(args.output, index=False)
    print(f"Predictions saved to {args.output}")


if __name__ == "__main__":
    main()
