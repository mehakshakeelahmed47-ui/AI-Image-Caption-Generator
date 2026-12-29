
import streamlit as st
from PIL import Image
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration

st.set_page_config(
    page_title="AI Image Caption Generator",
    page_icon="📸",
    layout="centered"
)

st.title("📸 AI Image Caption Generator")
st.write("Upload an image and let AI generate its caption!")

@st.cache_resource
def load_model():
    processor = BlipProcessor.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )
    model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )
    return processor, model

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Generate Caption"):
        with st.spinner("Generating caption..."):
            processor, model = load_model()

            inputs = processor(
                image,
                return_tensors="pt"
            )

            with torch.no_grad():
                output = model.generate(**inputs)

            caption = processor.decode(
                output[0],
                skip_special_tokens=True
            )

        st.success("Caption Generated Successfully!")
        st.write("### Generated Caption:")
        st.write(caption)
