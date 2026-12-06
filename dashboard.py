import streamlit as st 
import plotly.express as px
import pandas as pd
import os 
import warnings
from sidebar_accordion_menu import sidebar_accordion_menu
from streamlit_option_menu import option_menu
from modules.loadData import loadData

from components.sideBar import sideBar_render


warnings.filterwarnings("ignore")

#adding the page title 

st.set_page_config(page_title="PyBI Studio",page_icon="./assets/bar_chart.png",layout="wide")

#place elements side by side 



# ---------------------------
#fist step load the data   
#----------------------------

choose_value = sideBar_render()

if choose_value.lower() == "home":
     
   col1,col2 ,col3= st.columns([1,5,1],vertical_alignment="center",gap="small")


   with col1:
     first_image = st.image("./assets/Ultimate.png",width=60)


   with col3:
    first_image = st.image("./assets/Ultimate.png",width=60)
     
   with col2:

      st.markdown("""
        <h1 style="
            font-size: 30px;
            font-weight: 700;
            margin: 0;
            line-height: 1.2;
        ">
            Business Intelligence & Data Analytics 
        </h1>
        <p style="font-size: 15px; margin-top: 8px; text-align:center;">
            Explore · Analyze · Predict
        </p>
    """, unsafe_allow_html=True)
   
   
#using some css to move the content up in the page 
      st.markdown("""<style>div.block-container{padding-top:2.2rem;
                                          h1{text-align:center;}
                                          }
                                          </style>
                                              """,
                                              unsafe_allow_html=True)


elif choose_value.lower() == "load data":
    df = loadData()
    
      
    
    
 