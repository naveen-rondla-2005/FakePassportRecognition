import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
import os

# Import the main extraction function
from passport_extraction import extract_passport_info

# Page configuration
st.set_page_config(
    page_title="Passport Information Extraction",
    page_icon="🛂",
    layout="wide"
)

# Title and description
st.title("🛂 Passport Information Extraction System")
st.markdown("""
Upload a passport image to extract all information including:
- **MRZ** (Machine Readable Zone)
- **Personal Details** (Name, Passport Number, DOB, etc.)
- **Face Photo**
- **ICAO Validation**
""")

# Sidebar
with st.sidebar:
    st.header("📋 About")
    st.info("""
    This system uses:
    - EAST Text Detector
    - Tesseract OCR
    - OpenCV Preprocessing
    - Regex Pattern Matching
    - ICAO MRZ Validation
    """)
    
    st.header("⚙️ Features")
    st.success("""
    ✅ Dual MRZ Line Extraction
    ✅ Face Detection
    ✅ Field Parsing
    ✅ Check Digit Validation
    """)

    st.header("⚡ Performance")
    fast_mode = st.toggle("Fast mode (MRZ-only)", value=False)

# File uploader
uploaded_file = st.file_uploader("Choose a passport image...", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    # Display uploaded image
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📸 Uploaded Passport")
        image = Image.open(uploaded_file)
        st.image(image, use_container_width=True)
    
    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_path = tmp_file.name
    
    # Process button
    if st.button("🔍 Extract Information", type="primary", use_container_width=True):
        with st.spinner("Processing passport image..."):
            try:
                # Run extraction
                result = extract_passport_info(tmp_path, mode="fast" if fast_mode else "full")
                
                if result:
                    # Display results
                    st.success("✅ Extraction completed successfully!")
                    
                    # Performance Metrics Dashboard
                    if 'metrics' in result:
                        st.subheader("📊 Performance Metrics")
                        metrics = result['metrics']
                        
                        # Create columns for metrics
                        col1, col2, col3, col4 = st.columns(4)
                        
                        with col1:
                            st.metric("Total Time", f"{metrics['total_time']:.3f}s")
                            st.metric("Mode", metrics['mode'].upper())
                        
                        with col2:
                            st.metric("MRZ Lines", f"{metrics['mrz_lines_found']}/2")
                            st.metric("Fields Extracted", f"{metrics['fields_extracted']}/9")
                        
                        with col3:
                            st.metric("Image Size", f"{metrics['processed_size'][1]}×{metrics['processed_size'][0]}")
                            st.metric("MRZ Valid", "✓" if metrics['mrz_validation_passed'] else "✗")
                        
                        with col4:
                            st.metric("OCR Time", f"{metrics['ocr_time']:.3f}s")
                            st.metric("Load Time", f"{metrics['load_time']:.3f}s")
                        
                        # Detailed timing breakdown
                        with st.expander("📈 Detailed Timing Breakdown"):
                            timing_data = {
                                'Loading & Resizing': metrics['load_time'],
                                'Preprocessing': metrics['preprocess_time'],
                                'OCR Processing': metrics['ocr_time'],
                                'Field Parsing': metrics['parsing_time'],
                                'MRZ Validation': metrics['validation_time']
                            }
                            
                            # Create bar chart
                            import pandas as pd
                            df = pd.DataFrame(list(timing_data.items()), columns=['Process', 'Time (s)'])
                            st.bar_chart(df.set_index('Process'))
                            
                            # Show percentage breakdown
                            total = metrics['total_time']
                            for process, time_taken in timing_data.items():
                                percentage = (time_taken / total) * 100 if total > 0 else 0
                                st.write(f"**{process}**: {time_taken:.3f}s ({percentage:.1f}%)")
                    
                    # MRZ Lines
                    st.subheader("📄 MRZ Lines")
                    if result['mrz_lines']:
                        for i, line in enumerate(result['mrz_lines'], 1):
                            st.code(f"Line {i}: {line}", language="text")
                        
                        # MRZ Validation
                        validation = result['mrz_validation']
                        if validation['valid']:
                            st.success("✓ MRZ Validation: VALID")
                        else:
                            st.warning("⚠ MRZ Validation: INVALID")
                        
                        if validation.get('checks'):
                            st.write("**Validation Details:**")
                            for field, valid in validation['checks'].items():
                                icon = "✓" if valid else "✗"
                                st.write(f"{icon} {field.capitalize()}: {'PASS' if valid else 'FAIL'}")
                    else:
                        st.warning("No MRZ lines detected")
                    
                    # Extracted Fields
                    st.subheader("📋 Extracted Information")
                    fields = result['fields']
                    
                    if any(fields.values()):
                        # Create columns for better layout
                        field_col1, field_col2 = st.columns(2)
                        
                        field_mapping = {
                            'name': '👤 Name',
                            'passport_number': '🔢 Passport Number',
                            'nationality': '🌍 Nationality',
                            'date_of_birth': '🎂 Date of Birth',
                            'gender': '⚧ Gender',
                            'date_of_expiry': '📅 Expiry Date',
                            'date_of_issue': '📅 Issue Date',
                            'place_of_birth': '📍 Place of Birth'
                        }
                        
                        idx = 0
                        for field, label in field_mapping.items():
                            if fields.get(field):
                                col = field_col1 if idx % 2 == 0 else field_col2
                                with col:
                                    st.metric(label, fields[field])
                                idx += 1
                    else:
                        st.info("No additional fields extracted")
                    
                    with col2:
                        # MRZ Crop - PRIMARY OUTPUT
                        if result.get('mrz_crop') is not None:
                            st.subheader("📄 MRZ Region (PRIMARY)")
                            mrz_rgb = cv2.cvtColor(result['mrz_crop'], cv2.COLOR_GRAY2RGB) if len(result['mrz_crop'].shape) == 2 else cv2.cvtColor(result['mrz_crop'], cv2.COLOR_BGR2RGB)
                            st.image(mrz_rgb, use_container_width=True, caption="Extracted MRZ Zone - Main Output")
                        
                        # Annotated image
                        st.subheader("🖼️ Full Passport (Annotated)")
                        if result.get('result_image') is not None:
                            result_img = cv2.cvtColor(result['result_image'], cv2.COLOR_BGR2RGB)
                            st.image(result_img, use_container_width=True, caption="Green: MRZ (Primary) | Blue: Face (Optional)")
                        
                        # Face crop - optional
                        if result.get('face_crop') is not None:
                            with st.expander("👤 Face Crop (Optional Feature)"):
                                face_rgb = cv2.cvtColor(result['face_crop'], cv2.COLOR_BGR2RGB)
                                st.image(face_rgb, width=200)
                
                else:
                    st.error("Failed to process passport image")
                    
            except Exception as e:
                st.error(f"Error: {str(e)}")
                st.exception(e)
        
        # Clean up temp file
        try:
            os.unlink(tmp_path)
        except:
            pass

else:
    # Show sample instructions
    st.info("👆 Please upload a passport image to begin extraction")
    
    with st.expander("📖 How to use"):
        st.markdown("""
        1. Click **"Browse files"** above
        2. Select a passport image (JPG, JPEG, or PNG)
        3. Click **"Extract Information"**
        4. View the extracted data and annotated images
        
        **Note:** For best results, use clear, well-lit passport images.
        """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <small>Passport Information Extraction System | Hybrid CV Pipeline</small>
</div>
""", unsafe_allow_html=True)
