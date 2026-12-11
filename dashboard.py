import streamlit as st 
import plotly.express as px
import pandas as pd
import os 
import warnings
from sidebar_accordion_menu import sidebar_accordion_menu
from streamlit_option_menu import option_menu
from modules.loadData import loadData

from components.sideBar import sideBar_render
from modules.DataOverview import DataOverView
from modules.DataCleaning import DataCleaning
from modules.EDA import EDA
from modules.FeatureEngineering import FeatureEngineering
from modules.DataSplitting import DataSplitting
from modules.ModelSelection import ModelSelection
from modules.ModelTraining import ModelTraining
from modules.ModelEvaluation import ModelEvaluation
from modules.Predictions import Predictions
from modules.Reports import Reports
from modules.home import home 
from modules.project_history import initialize_project_history

initialize_project_history()

warnings.filterwarnings("ignore")

#adding the page title 

st.set_page_config(page_title="PyBI Studio",page_icon="./assets/bar_chart.png",layout="wide")

#place elements side by side 



# ---------------------------
#fist step load the data   
#----------------------------
if "project_history" not in st.session_state:
    st.session_state["project_history"] = []
    
choose_value = sideBar_render()

if choose_value.lower() == "home":
      home()

elif choose_value.lower() == "load data":
    df = loadData()
    
elif choose_value.lower() == "data overview":
        DataOverView()    
    


elif choose_value.lower() == "data cleaning":
         DataCleaning()
   
      
    
elif choose_value.lower() == "eda":
         EDA()
   

    
elif choose_value.lower() == "feature engineering":
        FeatureEngineering()      
    
 
 

elif choose_value.lower() == "data splitting":
        DataSplitting()      
     


elif choose_value.lower() == "model selection":
        ModelSelection()


elif choose_value.lower() == "model training":
        ModelTraining()
        
        
elif choose_value.lower() == "model evaluation":
        ModelEvaluation()        

elif choose_value.lower() == "predictions":
     Predictions()
   
              

elif choose_value.lower() ==  "reports":
             
      Reports()