import streamlit as st 
import pandas as pd 
from modules.descriptive_statistic import Descriptive_statistics



def loadData():
     # Check whether the dataset already exists in session state
     if 'dataset' not in st.session_state:
       #no dataset has beed loaded
       st.session_state['dataset'] = []
     if 'uploader_' not in st.session_state:
       st.session_state['uploader_'] = 0  
     if 'show_new_uploader' not in st.session_state:
       st.session_state['show_new_uploader'] = False  
     
     if 'first_uploaded' not in st.session_state:
       st.session_state['first_uploaded'] = False  
  
# ----------------------------------------------------------------------------
# FIRST STEP : allowing the user to load the dataset and display the data 
# ----------------------------------------------------------------------------

     fl = st.file_uploader(":file_folder: Upload a file",type=(["csv","txt","xlsx","xls"]))
     
     
     
     if fl is not None and not st.session_state.get('first_uploaded', False):
       try: 
        filename = fl.name
        st.success(f"the file {filename} Uploaded with success")
        if filename.endswith(".csv"):
          df = pd.read_csv(fl,encoding="UTF-8")
          
        elif filename.endswith((".xlsx",".xls")):
          df = pd.read_excel(fl)
          
        elif filename.endswith(".txt"):
           df =pd.read_csv(fl,sep=None,engine="python")
        
        #The dataset is now stored in Streamlit's session state and can be accessed again after a rerun  
        st.session_state['dataset'].append({'filename' : filename,'data':df})  
        st.session_state['first_uploaded'] = True          
       except Exception as e:
        st.error(f"Error loading file:{e}")
        
  
    
   
#------------------------------------------------------------------
#display the data 
#------------------------------------------------------------------
    
     if len(st.session_state['dataset']) > 0:
       for i, item in enumerate(st.session_state['dataset']):
         
         df = item['data']
         
         st.subheader(f"Dataset {i+1}:{item['filename']}")
         
         #display the first 5 rows
         st.dataframe(df.head(5))
        #  DataFrame = Descriptive_statistics(df,i)
        
              
         st.divider()
       button = st.button("Add another dataset")

       if button:
         st.session_state['show_new_uploader'] = True
         st.rerun()

    
       if st.session_state['show_new_uploader']:

        fl_new = st.file_uploader(
        "Upload another dataset",
        type=["csv", "txt", "xlsx", "xls"],
        key="uploader_" + str(st.session_state["uploader_"])
    )

        if fl_new is not None:
          
          try:
            filename = fl_new.name

            if filename.endswith(".csv"):
                df = pd.read_csv(fl_new, encoding="UTF-8")

            elif filename.endswith((".xlsx", ".xls")):
                df = pd.read_excel(fl_new)

            elif filename.endswith(".txt"):
                df = pd.read_csv(fl_new, sep=None, engine="python")

            st.session_state['dataset'].append({
                'filename': filename,
                'data': df
            })

            st.session_state['uploader_'] += 1
            st.session_state['show_new_uploader'] = False
            st.rerun()

          except Exception as e:
            st.error(f"Error loading file: {e}")
           
     else:
       st.info("Please Upload a dataset to start your Analysis.")
    