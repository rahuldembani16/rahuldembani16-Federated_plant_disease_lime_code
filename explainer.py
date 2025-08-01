import lime
from lime import lime_image
from visualization import save_lime_explanations
import config

def create_explainer(random_state=42):
    """
    Create a LIME image explainer
    """
    return lime_image.LimeImageExplainer(random_state=random_state)

def explain_prediction(model, image, timestamp=None):
    """
    Generate LIME explanation for a prediction
    
    Args:
        model: The trained model
        image: Preprocessed image (should be a single image, not a batch)
        timestamp: Optional timestamp for file naming
        
    Returns:
        explanation: The LIME explanation object
    """
    try:
        # Create explainer
        explainer = create_explainer()
        
        # Generate explanation
        explanation = explainer.explain_instance(
            image,
            model.predict,
            top_labels=config.LIME_TOP_LABELS,
            hide_color=config.LIME_HIDE_COLOR,
            num_samples=config.LIME_NUM_SAMPLES
        )
        
        # Save explanation visualizations
        save_lime_explanations(explanation, timestamp)
        
        return explanation
    except Exception as e:
        print(f"Error generating explanation: {e}")
        return None

def get_explanation_summary(explanation):
    """
    Get a text summary of the explanation
    
    Args:
        explanation: LIME explanation object
        
    Returns:
        summary: Text summary of the explanation
    """
    try:
        # Get the top label
        top_label = explanation.top_labels[0]
        
        # Get the explanation for the top label
        exp = explanation.local_exp[top_label]
        
        # Sort features by importance
        exp.sort(key=lambda x: x[1], reverse=True)
        
        # Create summary
        summary = "Explanation Summary:\n"
        summary += f"Top Label: {top_label}\n"
        summary += "Top Features (Importance):\n"
        
        # Add top 5 features
        for i, (feature, importance) in enumerate(exp[:5]):
            summary += f"  {i+1}. Feature {feature}: {importance:.4f}\n"
        
        return summary
    except Exception as e:
        print(f"Error generating explanation summary: {e}")
        return "Could not generate explanation summary"