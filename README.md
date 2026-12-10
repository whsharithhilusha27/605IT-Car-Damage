# 605IT Automated Car Damage Classification

This Streamlit app classifies a cropped photo of vehicle damage as Dent,
Scratch, or Cracked. It displays an illustrative repair-price range for
the predicted class.

## How to run the app

1. Extract the ZIP file.
2. Open the folder containing `app.py` in File Explorer.
3. Type `cmd` in the File Explorer address bar and press Enter.
4. Install the required packages:

   ```cmd
   python -m pip install -r requirements.txt
   ```

5. Start the app:

   ```cmd
   python -m streamlit run app.py 
   ```

6. Open the **Local URL** shown in Command Prompt and keep that window open.
7. Upload a photo cropped around one damaged area and click **Classify damage**.

## Required files

Keep `app.py` and `requirements.txt` beside the `models` folder. The `models`
folder contains `mobilenetv2_best.keras` and `mobilenetv2_classes.json`.

The repair-price range is for demonstration only and cannot be used as a quote.
