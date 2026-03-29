import torch
import numpy as np
from sklearn.cluster import KMeans
from src.interpretation import SAEInterpreter
from src.model_wrapper import get_default_device

def main():
    print("Loading SAE Interpreter...")
    interpreter = SAEInterpreter(
        checkpoint_path="artifacts/sae_checkpoint.pt",
        activations_path="data/processed/activations.pt",
        metadata_path="data/processed/metadata.json",
        device=get_default_device(),
    )
    
    interpreter.load()
    latents = interpreter.compute_latents()  # Shape: [num_tokens, latent_dim=1792]
    
    print(f"Latents matrix shape: {latents.shape}")
    
    # We want to cluster the *features* to find related groupings of concepts.
    # To do this, we transpose the latents matrix to treat each feature as a data point
    # with `num_tokens` dimensions.
    # Shape becomes: [1792, num_tokens]
    feature_profiles = latents.T.cpu().numpy()
    
    num_clusters = 10
    print(f"Running K-Means clustering locally on CPU to find {num_clusters} feature 'neighborhoods'...")
    
    kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(feature_profiles)
    
    print("\n✅ Clustering complete! Analyzing discovering conceptual families:\n")
    
    for cluster_id in range(num_clusters):
        features_in_cluster = np.where(cluster_labels == cluster_id)[0]
        print(f"=== CLUSTER {cluster_id} ===")
        print(f"Contains {len(features_in_cluster)} features.")
        
        if len(features_in_cluster) > 0:
            # Let's inspect the first highly active feature in this cluster as a proxy
            # Some features might be "dead" (always 0), so we find one that activates
            rep_feature = None
            top_text_snippets = []
            
            for f_idx in features_in_cluster[:5]:  # Check first few features
                top_examples = interpreter.get_top_examples_for_feature(feature_index=f_idx, top_k=5)
                # Ensure the feature actually fired (value > 0)
                if top_examples and top_examples[0]['feature_value'] > 0:
                    rep_feature = f_idx
                    top_text_snippets = [item['token_text'].strip() for item in top_examples if item['feature_value'] > 0]
                    break
            
            if rep_feature is not None:
                print(f"Representative Feature ID: {rep_feature}")
                print(f"Top clustered semantic tokens: {', '.join(top_text_snippets)}")
            else:
                print("This cluster predominantly represents 'dead' features or extremely rare activations.")
        
        print("-" * 50)

if __name__ == "__main__":
    main()
