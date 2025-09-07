from flask import Flask, request, render_template, redirect, url_for, flash, jsonify
from flask_mysqldb import MySQL
import bcrypt
import re
import os
import numpy as np
import pandas as pd
import plotly
import plotly.express as px
import plotly.graph_objects as go
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet import preprocess_input
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess
from PIL import Image
import cv2
import pickle
from werkzeug.utils import secure_filename
from skimage.transform import resize
import google.generativeai as genai
import requests
import json

# Initialize Flask app
app = Flask(__name__)

# =============================================
# ROUTES SECTION
# =============================================

@app.route("/index")
def index():
    """Render the home page"""
    return render_template("index.html")

@app.route("/Upload")
def Upload():
    """Render the upload page"""
    return render_template("Upload.html")

@app.route("/contact")
def contact():
    """Render the upload page"""
    return render_template("contact.html")

@app.route("/explainability")
def explainability():
    """Render the upload page"""
    return render_template("explainability.html")

@app.route("/how_it_works")
def how_it_works():
    """Render the upload page"""
    return render_template("how-it-works.html")

@app.route("/about")
def about():
    """Render the upload page"""
    return render_template("about.html")

# =============================================
# MODEL LOADING SECTION
# =============================================

def load_classification_model():
    """Load the skin condition classification model from a pickle file"""
    try:
        with open('model.pkl', 'rb') as file:
            model = pickle.load(file)
        return model
    except Exception as e:
        print(f"Error loading classification model: {e}")
        return None

classification_model = load_classification_model()

# Class labels for classification
class_labels = [
    'Actinic keratosis', 'Basal cell carcinoma', 'Dermatofibroma', 'Melanoma', 'Nevus',
    'Pigmented benign keratosis', 'Seborrheic keratosis', 'Squamous cell carcinoma', 'Vascular lesion'
]

def load_segmentation_model():
    """Load the image segmentation model"""
    try:
        model_path = r"model (1).keras"
        return load_model(model_path, safe_mode=False)
    except Exception as e:
        print(f"Error loading segmentation model: {e}")
        return None

segmentation_model = load_segmentation_model()

# =============================================
# IMAGE PROCESSING UTILITIES
# =============================================

# Set upload folder and allowed extensions
app.config['UPLOAD_FOLDER'] = 'static/uploads/'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'gif'}
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

def allowed_file(filename):
    """Check if the file has an allowed extension"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def preprocess_for_classification(img_path):
    """Preprocess image for classification model"""
    try:
        img = Image.open(img_path).resize((256, 256))
        img_array = np.array(img)
        if img_array.shape[-1] != 3:
            img_array = np.stack([img_array] * 3, axis=-1)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)
        return img_array
    except Exception as e:
        print(f"Error preprocessing for classification: {e}")
        return None

def preprocess_for_segmentation(img_path):
    """Preprocess image for segmentation model"""
    try:
        img = cv2.imread(img_path)
        imge_shape = img.shape
        if img is None:
            return None, None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = resize(img, (128, 128, 3), mode='constant', preserve_range=True)
        return np.expand_dims(img_resized, axis=0), imge_shape
    except Exception as e:
        print(f"Error preprocessing for segmentation: {e}")
        return None, None

# =============================================
# PREDICTION FUNCTIONS
# =============================================

def predict_classification(img_path):
    """Predict skin condition from image and return all probabilities"""
    try:
        img_array = preprocess_for_classification(img_path)
        if img_array is None:
            return None, None, None
        
        predictions = classification_model.predict(img_array)
        predicted_class = np.argmax(predictions, axis=1)
        confidence = np.max(predictions)
        
        # Get all probabilities and pair with class labels
        all_probabilities = predictions[0]
        probability_dict = {class_labels[i]: float(all_probabilities[i]) for i in range(len(class_labels))}
        
        return predicted_class, confidence, probability_dict
    except Exception as e:
        print(f"Error in classification prediction: {e}")
        return None, None, None

def predict_segmentation(img_path):
    """Generate segmentation mask from image"""
    try:
        img_array, imge_shape = preprocess_for_segmentation(img_path)
        if img_array is None:
            return None, None
        pred_mask = segmentation_model.predict(img_array, verbose=0)
        mask = (pred_mask > 0.5).astype(np.uint8).squeeze()
        return mask, imge_shape
    except Exception as e:
        print(f"Error in segmentation prediction: {e}")
        return None, None

def overlay_images(original, mask, alpha=0.4):
    """Overlay segmentation mask on original image"""
    try:
        if original.shape[:2] != mask.shape[:2]:
            mask = cv2.resize(mask, (original.shape[1], original.shape[0]))
        if len(original.shape) == 2 or original.shape[2] == 1:
            original = np.dstack((original, original, original))
        if len(mask.shape) == 2 or mask.shape[2] == 1:
            mask = np.dstack((mask, mask, mask))
        if mask.max() <= 1:
            mask = (mask * 255).astype(np.uint8)
        blended = cv2.addWeighted(original, alpha, mask, 1 - alpha, 0)
        return blended
    except Exception as e:
        print(f"Error in image overlay: {e}")
        return None

# =============================================
# GEMINI AI INTEGRATION
# =============================================

# Configure Gemini API Key
genai.configure(api_key="AIzaSyCROwkWQyq5PDWsTmRrhaXHEnzyTL1TLI0")
model = genai.GenerativeModel('gemini-2.5-flash')

def generate_skin_cancer_info(skin_condition_label):
    """
    Generate structured information about a skin condition using Gemini AI
    Returns a dictionary with four sections: description, symptoms, treatments, references
    """
    prompt = f"""
    You are a medical expert providing structured information about skin conditions.
    For the condition: {skin_condition_label}
    
    Provide the information in this exact JSON format:
    {{
        "description": "Detailed description of the condition",
        "symptoms": ["List", "of", "symptoms"],
        "treatments": ["List", "of", "treatment options"],
        "references": ["List", "of", "specialist references or recommendations"]
    }}
    
    All fields must be included. Use arrays for symptoms, treatments and references.
    """
    
    try:
        response = model.generate_content(prompt)
        # Extract the JSON content from the response
        response_text = response.text
        
        # Clean the response to extract just the JSON part
        if '```json' in response_text:
            json_str = response_text.split('```json')[1].split('```')[0].strip()
        elif '```' in response_text:
            json_str = response_text.split('```')[1].strip()
        else:
            json_str = response_text.strip()
        
        # Parse the JSON into a dictionary
        result = json.loads(json_str)
        
        # Validate the structure
        required_keys = ['description', 'symptoms', 'treatments', 'references']
        for key in required_keys:
            if key not in result:
                result[key] = f"No {key.replace('_', ' ')} information available"
        
        return result
        
    except Exception as e:
        print(f"Error generating Gemini content: {e}")
        # Return a default structured response if there's an error
        return {
            "description": "Information not available at this time.",
            "symptoms": ["No symptoms information available"],
            "treatments": ["No treatment information available"],
            "references": ["No specialist references available"]
        }

def format_gemini_response(gemini_dict):
    """
    Convert the Gemini dictionary response into HTML formatted sections
    Each section is properly formatted with lists and paragraphs
    """
    formatted = {
        "description": format_section(gemini_dict.get("description", "")),
        "symptoms": format_section(gemini_dict.get("symptoms", []), is_list=True),
        "treatments": format_section(gemini_dict.get("treatments", []), is_list=True),
        "references": format_section(gemini_dict.get("references", []), is_list=True)
    }
    return formatted

def format_section(content, is_list=False):
    """
    Helper function to format a single section of the Gemini response
    Converts lists to HTML unordered lists and handles plain text
    """
    import re
    
    if is_list and isinstance(content, list):
        # Format list items
        items = []
        for item in content:
            # Convert markdown links to HTML
            item = re.sub(r'\[(.*?)\]\((.*?)\)', r'<a href="\2" target="_blank">\1</a>', item)
            items.append(f"<li>{item}</li>")
        return f"<ul>{''.join(items)}</ul>"
    else:
        # Format plain text
        if isinstance(content, list):
            content = " ".join(content)
        
        # Convert markdown links to HTML
        content = re.sub(r'\[(.*?)\]\((.*?)\)', r'<a href="\2" target="_blank">\1</a>', content)
        
        # Convert line breaks to paragraphs
        paragraphs = [f"<p>{p.strip()}</p>" for p in content.split('\n') if p.strip()]
        return "".join(paragraphs)

# =============================================
# MAIN UPLOAD AND PREDICTION ROUTE
# =============================================

@app.route('/upload_and_predict', methods=['GET', 'POST'])
def upload_and_predict():
    """Handle image upload, processing, and prediction"""
    if request.method == 'POST':
        # Validate file upload
        if 'file' not in request.files:
            return 'No file part', 400
        file = request.files['file']
        if file.filename == '':
            return 'No selected file', 400
        
        if file and allowed_file(file.filename):
            try:
                # Save the uploaded file
                filename = secure_filename(file.filename)
                file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(file_path)

                # Classification Prediction
                predicted_class, confidence, probability_dict = predict_classification(file_path)
                if predicted_class is None or confidence is None or probability_dict is None:
                    return "Error processing image for classification", 500
                
                predicted_label = class_labels[predicted_class[0]]
                confidence_percentage = round(confidence * 100, 2)

                # Get Gemini API Response
                gemini_response = generate_skin_cancer_info(predicted_label)
                formatted_gemini = format_gemini_response(gemini_response)

                # Segmentation Prediction
                mask, imge_shape = predict_segmentation(file_path)
                if mask is None:
                    return "Error processing image for segmentation", 500
                
                mask = cv2.resize(mask, (imge_shape[1], imge_shape[0]), interpolation=cv2.INTER_NEAREST)
                original = cv2.imread(file_path)
                original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
                blended = overlay_images(original, mask)

                # Save images for display
                original_path = os.path.join(app.config['UPLOAD_FOLDER'], 'original_' + filename)
                mask_path = os.path.join(app.config['UPLOAD_FOLDER'], 'mask_' + filename)
                blended_path = os.path.join(app.config['UPLOAD_FOLDER'], 'blended_' + filename)

                cv2.imwrite(original_path, cv2.cvtColor(original, cv2.COLOR_RGB2BGR))
                cv2.imwrite(mask_path, mask * 255)
                cv2.imwrite(blended_path, cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))

                # Prepare risk assessment data
                risk_assessment = []
                for condition, prob in probability_dict.items():
                    percentage = round(prob * 100, 2)
                    # Determine risk level and color based on percentage
                    if percentage > 50:
                        risk_level = "High"
                        color = "red"
                    elif percentage > 20:
                        risk_level = "Medium"
                        color = "yellow"
                    else:
                        risk_level = "Low"
                        color = "green"
                    
                    risk_assessment.append({
                        'condition': condition,
                        'percentage': percentage,
                        'risk_level': risk_level,
                        'color': color
                    })

                # Sort by percentage (descending)
                risk_assessment.sort(key=lambda x: x['percentage'], reverse=True)

                return render_template(
                    'Upload.html',
                    image=filename,
                    predicted_label=predicted_label,
                    confidence=confidence_percentage,
                    original=original_path,
                    mask=mask_path,
                    blended=blended_path,
                    result=formatted_gemini,
                    risk_assessment=risk_assessment
                )
            
            except Exception as e:
                print(f"Error in upload_and_predict: {e}")
                return "Internal server error", 500
        else:
            return 'Invalid file format', 400

    return render_template('Upload.html')

# =============================================
# MODEL CARD DATA AND ROUTES
# =============================================

# Load training data for both models
resnet_data = pd.read_csv("resnet_training_results.csv")
efficientnet_data = pd.read_csv("efficientnet_training_results.csv")

# Common labels for both models
class_labels = [
    'Actinic keratosis', 'Basal cell carcinoma', 'Dermatofibroma', 'Melanoma', 'Nevus',
    'Pigmented benign keratosis', 'Seborrheic keratosis', 'Squamous cell carcinoma', 'Vascular lesion'
]

def create_plot(df, y_col, color1, color2):
    """Helper function to create training plots"""
    epochs = df.index
    train_values = df[y_col]
    val_values = df[f'val_{y_col}']

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=epochs, y=train_values, mode='lines', 
        name=f'Training {y_col}', line=dict(color=color1)))
    fig.add_trace(go.Scatter(
        x=epochs, y=val_values, mode='lines', 
        name=f'Validation {y_col}', line=dict(color=color2)))
    
    fig.update_layout(
        xaxis_title='Epoch',
        yaxis_title=y_col.capitalize(),
        legend=dict(x=0.5, y=1.15, orientation='h'),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=40, r=40, b=40, t=40),
        autosize=True)
    return fig

# ResNet50 Model Card Routes
@app.route("/resnet_data_distribution")
def resnet_data_distribution():
    try:
        values = [1995, 1997, 1991, 1998, 1999, 1996, 1999, 1994, 1992]
        data = pd.DataFrame({'Categories': class_labels, 'Number of Cases': values})

        fig = px.bar(
            data,
            x='Categories',
            y='Number of Cases',
            color='Categories',
            color_discrete_sequence=px.colors.qualitative.Pastel,
            text='Number of Cases'
        )

        fig.update_layout(
            xaxis_title='',
            yaxis_title='Number of Images',
            xaxis=dict(tickangle=-45),
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            showlegend=False
        )
        return jsonify(json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder))
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route("/resnet_predictions_stats")
def resnet_predictions_stats():
    try:
        confusion_matrix = np.array([
            [766, 0, 0, 0, 33, 4, 0, 1, 0],
            [1, 715, 1, 2, 0, 6, 1, 6, 0],
            [0, 0, 709, 0, 0, 1, 0, 1, 0],
            [0, 2, 2, 632, 10, 7, 88, 1, 0],
            [104, 4, 1, 12, 644, 5, 0, 2, 0],
            [8, 14, 3, 2, 3, 704, 1, 15, 3],
            [0, 0, 0, 24, 0, 0, 701, 0, 0],
            [0, 7, 0, 0, 3, 8, 0, 703, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 701]
        ])
        
        correct_predictions = np.trace(confusion_matrix)
        wrong_predictions = np.sum(confusion_matrix) - correct_predictions

        df = pd.DataFrame({
            "Type": ["Correct Predictions", "Wrong Predictions"],
            "Count": [correct_predictions, wrong_predictions]
        })

        fig = px.bar(
            df, x="Type", y="Count",
            color="Type",
            color_discrete_map={
                "Correct Predictions": "#3b82f6",
                "Wrong Predictions": "#ef4444"
            }
        )

        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        return jsonify(json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder))
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route("/resnet_confusion_matrix")
def resnet_confusion_matrix():
    try:
        confusion_matrix = np.array([
            [766, 0, 0, 0, 33, 4, 0, 1, 0],
            [1, 715, 1, 2, 0, 6, 1, 6, 0],
            [0, 0, 709, 0, 0, 1, 0, 1, 0],
            [0, 2, 2, 632, 10, 7, 88, 1, 0],
            [104, 4, 1, 12, 644, 5, 0, 2, 0],
            [8, 14, 3, 2, 3, 704, 1, 15, 3],
            [0, 0, 0, 24, 0, 0, 701, 0, 0],
            [0, 7, 0, 0, 3, 8, 0, 703, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 701]
        ])

        fig = px.imshow(
            confusion_matrix,
            labels=dict(x="Predicted", y="Actual", color="Count"),
            x=class_labels,
            y=class_labels,
            color_continuous_scale='Blues',
            aspect="auto",
            text_auto=True
        )

        fig.update_layout(
            xaxis_title='Predicted Label',
            yaxis_title='True Label',
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            xaxis=dict(tickangle=45)
        )
        return jsonify(json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder))
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route("/resnet_loss_plot")
def resnet_loss_plot():
    fig = create_plot(
        resnet_data, 'loss', 
        '#3b82f6', '#ef4444'
    )
    return jsonify(json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder))

@app.route("/resnet_accuracy_plot")
def resnet_accuracy_plot():
    fig = create_plot(
        resnet_data, 'accuracy', 
        '#10b981', '#f59e0b'
    )
    return jsonify(json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder))

# EfficientNetB0 Model Card Routes
@app.route("/efficientnet_data_distribution")
def efficientnet_data_distribution():
    try:
        values = [1995, 1997, 1991, 1998, 1999, 1996, 1999, 1994, 1992]
        data = pd.DataFrame({'Categories': class_labels, 'Number of Cases': values})

        fig = px.bar(
            data,
            x='Categories',
            y='Number of Cases',
            color='Categories',
            color_discrete_sequence=px.colors.qualitative.Pastel,
            text='Number of Cases'
        )

        fig.update_layout(
            xaxis_title='',
            yaxis_title='Number of Images',
            xaxis=dict(tickangle=-45),
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            showlegend=False
        )
        return jsonify(json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder))
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route("/efficientnet_predictions_stats")
def efficientnet_predictions_stats():
    try:
        confusion_matrix = np.array([
            [760, 2, 1, 0, 35, 5, 0, 1, 0],
            [2, 710, 2, 3, 0, 7, 1, 7, 0],
            [1, 1, 705, 0, 1, 2, 0, 2, 0],
            [0, 3, 3, 630, 12, 8, 85, 3, 0],
            [105, 5, 2, 13, 640, 6, 0, 3, 0],
            [9, 15, 4, 3, 4, 700, 2, 16, 4],
            [0, 1, 0, 25, 0, 1, 700, 0, 0],
            [1, 8, 1, 1, 4, 9, 0, 700, 0],
            [0, 0, 0, 0, 0, 1, 0, 0, 700]
        ])
        
        correct_predictions = np.trace(confusion_matrix)
        wrong_predictions = np.sum(confusion_matrix) - correct_predictions

        df = pd.DataFrame({
            "Type": ["Correct Predictions", "Wrong Predictions"],
            "Count": [correct_predictions, wrong_predictions]
        })

        fig = px.bar(
            df, x="Type", y="Count",
            color="Type",
            color_discrete_map={
                "Correct Predictions": "#10b981",
                "Wrong Predictions": "#ef4444"
            }
        )

        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        return jsonify(json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder))
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route("/efficientnet_confusion_matrix")
def efficientnet_confusion_matrix():
    try:
# Manually extracted confusion matrix values
        confusion_matrix = np.array([
            [758, 1,   0,   0,  37,  4,   0,  4,  0],
            [3,   714, 1,   0,   2,  1,   0, 11, 0],
            [0,   0,   710, 1,   0,  0,   0,  0, 0],
            [1,   1,   2,  650,  9,  1,  77,  1, 0],
            [105, 0,   0,   9, 651, 3,   0,  2, 2],
            [9,   7,   3,   4,   0, 717,  1, 12, 0],
            [0,   0,   0,  23,   0,  0, 702, 0, 0],
            [1,   2,   0,   0,   0,  0,   3, 715, 0],
            [0,   0,   0,   0,   0,  0,   0,  0, 701]
        ])

        fig = px.imshow(
            confusion_matrix,
            labels=dict(x="Predicted", y="Actual", color="Count"),
            x=class_labels,
            y=class_labels,
            color_continuous_scale='Greens',
            aspect="auto",
            text_auto=True
        )

        fig.update_layout(
            xaxis_title='Predicted Label',
            yaxis_title='True Label',
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            xaxis=dict(tickangle=45)
        )
        return jsonify(json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder))
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route("/efficientnet_loss_plot")
def efficientnet_loss_plot():
    fig = create_plot(
        efficientnet_data, 'loss', 
        '#10b981', '#ef4444'
    )
    return jsonify(json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder))

@app.route("/efficientnet_accuracy_plot")
def efficientnet_accuracy_plot():
    fig = create_plot(
        efficientnet_data, 'accuracy', 
        '#3b82f6', '#f59e0b'
    )
    return jsonify(json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder))

# Model Card Pages
@app.route('/Resnet50_model_card')
def Resnet50_model_card():
    return render_template('Resnet50_model_card.html')

@app.route('/EfficientNetB0_model_card')
def EfficientNetB0_model_card():
    return render_template('EfficientNetB0_model_card.html')

# =============================================
# APPLICATION ENTRY POINT
# =============================================

if __name__ == "__main__":
    app.run(debug=True)