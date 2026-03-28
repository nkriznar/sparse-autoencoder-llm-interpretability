from src.interpretation import SAEInterpreter


def main():
    interpreter = SAEInterpreter(
        checkpoint_path="artifacts/sae_checkpoint.pt",
        activations_path="data/processed/activations.pt",
        metadata_path="data/processed/metadata.json",
        device="cpu",
    )

    interpreter.load()
    latents = interpreter.compute_latents()

    print("Interpreter loaded successfully.")
    print(f"Latent matrix shape: {latents.shape}")

    ranked_features = interpreter.rank_features_by_max_activation(top_k=20)

    print("\nTop 20 features by maximum activation:\n")

    for item in ranked_features:
        print(f"Rank: {item['rank']}")
        print(f"Feature index: {item['feature_index']}")
        print(f"Max feature value: {item['max_feature_value']:.6f}")
        print(f"Row index of max: {item['row_index_of_max']}")
        print(f"Token text: '{item['token_text']}'")
        print(f"Token index: {item['token_index']}")
        print(f"Prompt: {item['prompt_text']}")
        print("-" * 80)


if __name__ == "__main__":
    main()