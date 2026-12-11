import streamlit as st 
import pandas as pd
import numpy as np 
import plotly_express as ex
# from modules.loadData import loadData
 



def Descriptive_statistics(df,i):
     
    
 if df is not None:     
     
     st.subheader("Descriptive Statistics")
     numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

     if numeric_cols:
       selected_cols = st.multiselect("Select numerical Columns",numeric_cols,default=numeric_cols,key=f"numerical_columns_{i}")
       
# ==========================================
# CUSTOMIZE MULTISELECT COLORS
# ==========================================

       st.markdown("""
<style>

/* Selected options background */
[data-baseweb="tag"] {
    background-color: #880e4f !important;
    color: white !important;
    border-radius: 6px !important;
}

/* Selected options text */
[data-baseweb="tag"] span {
    color: white !important;
}

/* Remove icon */
[data-baseweb="tag"] svg {
    fill: white !important;
}

/* Hover effect */
[data-baseweb="tag"]:hover {
    background-color: #a91b68 !important;
}

</style>
""", unsafe_allow_html=True)
      
       if selected_cols:
        #show the descriptive statistics 
         statstics = df[selected_cols].describe().T
        
        #claculate the mode and return the first mode appeared
         statstics["mode"] = df[selected_cols].mode().iloc[0]
        
         dataFrame = st.dataframe(statstics)
         return dataFrame
        
    
       else:
         st.warning("Please Select at least One column")
     else:
    
         st.error("No numerical column found in the dataSet")   