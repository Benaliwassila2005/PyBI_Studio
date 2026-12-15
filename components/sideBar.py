import streamlit as st 
from streamlit_option_menu import option_menu
import pandas as pd 
import plotly.express as px



def sideBar_render():
    
    
    #sideBar using the streamlit-option-menu 
    
    with st.sidebar:
        choose = option_menu("ML Workflow",
        ["Home","Load Data","Data overview",
         "Data Cleaning","EDA","Feature Engineering",
         "Data Splitting","Model Selection",
         "Model Training","Model Evaluation",
         "Predictions","Reports"],
                             
          icons=["house","cloud-upload","clipboard-data",
                 "broom","bar-chart-line","gear","diagram-3",
                 "list-check","cpu",
                 "clipboard-check","graph-up-arrow",
                 "file-earmark-bar-graph"],default_index=0,
          styles={
              "container":{"padding":5,"background-color":"white"},
                              "nav-link": {
        "color": "black",
        "font-size": "16px"
    },
    "nav-link-selected": {
        "background-color": "#880e4f",
        "color": "white"},
      "menu-title": {
        "color": "black",
        "font-size": "20px",
        "font-weight": "bold"
    },
      
      
      
          })
        
       
        
        
        
    return choose    
        
    