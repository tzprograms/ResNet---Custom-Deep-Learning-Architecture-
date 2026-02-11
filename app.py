import streamlit as st
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

st.set_page_config(page_title="ResNet - Custom Residual Network Deep Learning Architecture", layout="wide")

# Load model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("RNN_model.h5")

model = load_model()

class_names = ['Airplane', 'Automobile', 'Bird', 'Cat', 'Deer',
               'Dog', 'Frog', 'Horse', 'Ship', 'Truck']


def make_gradcam_heatmap(img_array, model, last_conv_layer_name):

    grad_model = tf.keras.models.Model(
        inputs=model.input,
        outputs=[
            model.get_layer(last_conv_layer_name).output,
            model.output
        ],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)

        # If predictions comes as list, extract tensor
        if isinstance(predictions, list):
            predictions = predictions[0]

        pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)	

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]

    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)

    heatmap = tf.image.resize(tf.expand_dims(heatmap, -1), (32, 32))

    return tf.squeeze(heatmap).numpy()





st.sidebar.title("Navigation")
menu = st.sidebar.radio("Go to", 
                        ["Project Overview", 
                         "System Architecture",
                         "Model Performance",
                         "Live Prediction",
                         "Explainable AI",
                         "Skills Acquired"])

# -----------------------
# 1️⃣ PROJECT OVERVIEW
# -----------------------
if menu == "Project Overview":
    st.title("ResNet - Custom Residual Network Deep Learning Architecture")
    st.write("""
    This project implements a custom Residual Neural Network architecture
    trained on CIFAR-10 dataset to solve multi-class image classification.
    Final Validation Accuracy: 86.51%
    """)

# -----------------------
# 2️⃣ ARCHITECTURE
# -----------------------
elif menu == "System Architecture":
    st.title("System Architecture")
    st.image("architecture.png")

    st.write("""
    Residual blocks enable deep learning by solving vanishing gradient problem 
    using skip connections.
    """)

# -----------------------
# 3️⃣ MODEL PERFORMANCE
# -----------------------
elif menu == "Model Performance":
    st.title("Training Performance")

    st.image("accuracy_plot.png", caption="Accuracy Graph")
    st.image("loss_plot.png", caption="Loss Graph")

# -----------------------
# 4️⃣ LIVE PREDICTION
# -----------------------
elif menu == "Live Prediction":
    st.title("Upload Image for Prediction")

    uploaded_file = st.file_uploader("Upload Image", type=["png","jpg","jpeg"])

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB").resize((32,32))

        img_array = np.array(image)/255.0
        img_array = np.expand_dims(img_array, axis=0)

        prediction = model.predict(img_array)
        predicted_class = class_names[np.argmax(prediction)]
        confidence = np.max(prediction) * 100

        st.image(image, caption="Uploaded Image")
        st.success(f"Prediction: {predicted_class}")
        st.write(f"Confidence: {confidence:.2f}%")

        st.bar_chart(prediction[0])
        
# -----------------------
# 4️⃣ Explainable AI
# -----------------------
        
elif menu == "Explainable AI":
    st.title("Explainable AI - Grad-CAM Visualization")

    uploaded_file = st.file_uploader("Upload Image for Explainability", type=["png","jpg","jpeg"])

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB").resize((32,32))
        img_array = np.array(image).astype("float32") / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Get last convolution layer automatically
        last_conv_layer = [layer.name for layer in model.layers if 'conv2d' in layer.name][-1]

        heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer)

        fig, ax = plt.subplots(1,3, figsize=(10,4))

        ax[0].imshow(image)
        ax[0].set_title("Input")
        ax[0].axis("off")

        ax[1].imshow(heatmap, cmap="jet")
        ax[1].set_title("AI Focus")
        ax[1].axis("off")

        ax[2].imshow(image)
        ax[2].imshow(heatmap, cmap="jet", alpha=0.5)
        ax[2].set_title("Overlay")
        ax[2].axis("off")

        st.pyplot(fig)


# -----------------------
# 5️⃣ SKILLS
# -----------------------
elif menu == "Skills Acquired":
    st.title("Skills Acquired")

    st.write("""
    • Deep Learning Architecture Design  
    • Residual Networks  
    • Transfer Learning Concepts  
    • Data Augmentation  
    • Explainable AI (Grad-CAM)  
    • Model Optimization  
    • Performance Visualization  
    • Streamlit Deployment  
    """)
