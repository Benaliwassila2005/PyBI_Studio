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