import numpy as np

def fuse_predictions(cnn_probs, xgb_probs, w_cnn=0.6, w_xgb=0.4):
    """
    Weighted probability fusion of CNN and XGBoost outputs.

    Args:
        cnn_probs (np.ndarray): CNN softmax probabilities
        xgb_probs (np.ndarray): XGBoost probabilities
        w_cnn (float): Weight for CNN
        w_xgb (float): Weight for XGBoost

    Returns:
        final_idx (int): predicted class index
        confidence (float): max probability
        fused_probs (np.ndarray): fused probability vector
    """

    cnn_probs = np.array(cnn_probs)
    xgb_probs = np.array(xgb_probs)

    if cnn_probs.shape != xgb_probs.shape:
        raise ValueError("CNN and XGBoost probability shapes do not match")

    fused_probs = (w_cnn * cnn_probs) + (w_xgb * xgb_probs)

    final_idx = int(np.argmax(fused_probs))
    confidence = float(np.max(fused_probs))

    return final_idx, confidence, fused_probs
