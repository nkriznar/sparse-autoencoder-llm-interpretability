from src.interpretation import SAEInterpreter
from src.model_wrapper import get_default_device


def main():
    interpreter = SAEInterpreter(
        checkpoint_path="artifacts/sae_checkpoint.pt",
        activations_path="data/processed/activations.pt",
        metadata_path="data/processed/metadata.json",
        device=get_default_device(),
    )

    interpreter.load()
    latents = interpreter.compute_latents()

    print("Interpreter loaded successfully.")
    print(f"Latent matrix shape: {latents.shape}")

    feature_index = 10
    top_examples = interpreter.get_top_examples_for_feature(feature_index=feature_index, top_k=10)

    print(f"\nTop examples for feature {feature_index}:\n")

    for item in top_examples:
        print(f"Rank: {item['rank']}")
        print(f"Row index: {item['row_index']}")
        print(f"Feature value: {item['feature_value']:.6f}")
        print(f"Token text: '{item['token_text']}'")
        print(f"Token index: {item['token_index']}")
        print(f"Prompt: {item['prompt_text']}")
        print("-" * 80)


if __name__ == "__main__":
    main()