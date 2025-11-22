import tkinter as tk
from tkinter import filedialog
from tkinter import messagebox
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import predict  # Import the predict module

# Create the main window
root = tk.Tk()
root.title("Flower Classification")
root.geometry("800x800")  # Adjusted window size for better layout

# Variable to store image path and CSV file path
image_path_var = tk.StringVar()
csv_path_var = tk.StringVar()

 

# Function to browse and select an image
def browse_image():
    filepath = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg;*.jpeg;*.png")])
    if filepath:
        image_path_var.set(filepath)

# Function to browse and select a CSV file
def browse_csv():
    filepath = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
    if filepath:
        csv_path_var.set(filepath)

# Function to process the CSV file and return predictions
def process_csv():
    csv_path = csv_path_var.get()

    if csv_path:
        try:
            # Load the CSV file into a DataFrame
            df = pd.read_csv(csv_path)

            # Load and process data (same logic from flower_Classification_CSV.py)
            file_name = "iris.csv"
            data = pd.read_csv(file_name)

            # Extract features and labels
            X = data.iloc[:, 1:5]  # Features: SepalLengthCm, SepalWidthCm, PetalLengthCm, PetalWidthCm
            y = data['Species']    # Target: Species

            # Encode labels (converting strings to numerical values)
            label_encoder = LabelEncoder()
            y_encoded = label_encoder.fit_transform(y)

            # Split data into training and testing sets
            X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.3, random_state=42)

            # Train a Random Forest Classifier
            clf = RandomForestClassifier(n_estimators=100, random_state=42)
            clf.fit(X_train, y_train)

            # Predict on the test set
            y_pred = clf.predict(X_test)

            # Calculate accuracy
            accuracy = accuracy_score(y_test, y_pred)

            # Prepare the result output
            results = []
            results.append(f"Model Prediction Accuracy: {accuracy}")
            results.append("Test Samples Prediction:")

            for i, prediction in enumerate(y_pred):
                results.append(f"Sample {i+1}: Predicted - {label_encoder.inverse_transform([prediction])[0]}, Actual - {label_encoder.inverse_transform([y_test[i]])[0]}")

            # Update the result text box with the predictions
            result_text.delete(1.0, tk.END)  # Clear any existing content
            result_text.insert(tk.END, "\n".join(results))  # Insert new results

            messagebox.showinfo("CSV Processed", "CSV processing completed successfully!")
        except Exception as e:
            messagebox.showerror("Error", f"Error in processing the CSV file: {e}")
    else:
        messagebox.showwarning("Input Error", "Please select a CSV file.")
 
 # Function to predict the result from an image
def show_result():
    image_path = image_path_var.get()
    
    if image_path:
        try:
            # Call the classify_iris_species function from predict.py
            species, confidence = predict.classify_iris_species(image_path)
            
            # Display the result in the label
            result_label.config(text=f"Prediction: {species}, Confidence: {confidence*100:.2f}%")
            
            # Check if the prediction confidence is greater than 50%
            if confidence > 0.5:
                messagebox.showinfo("Result", f"🎉 Congratulations! Match found with {species} 🎉")
            else:
                messagebox.showinfo("Result", f"😞 Oops! No match found. Try again! 😞")
        
        except Exception as e:
            messagebox.showerror("Error", f"Error in processing the image: {e}")
    else:
        messagebox.showwarning("Input Error", "Please select an image.")

# UI elements
title_label = tk.Label(root, text="Flower Classification", font=("Arial", 24, "bold"), bg="lightblue", pady=10)
title_label.pack(fill=tk.X)

browse_image_button = tk.Button(root, text="Browse Image", command=browse_image, bg="lightgreen", width=25, font=("Arial", 12))
browse_image_button.pack(pady=10)

path_entry = tk.Entry(root, textvariable=image_path_var, width=70, font=("Arial", 12))
path_entry.pack(pady=10)

result_button = tk.Button(root, text="Show Result", command=show_result, bg="lightcoral", width=25, font=("Arial", 12))
result_button.pack(pady=10)

# Prediction rate box (displaying result)
prediction_box_label = tk.Label(root, text="Prediction Result:", font=("Arial", 16), pady=10)
prediction_box_label.pack()

result_label = tk.Label(root, text="Prediction: N/A", font=("Arial", 14), fg="blue", wraplength=700, justify="left")
result_label.pack(pady=10)

# CSV file upload button and box
browse_csv_button = tk.Button(root, text="Browse CSV File", command=browse_csv, bg="lightblue", width=25, font=("Arial", 12))
browse_csv_button.pack(pady=10)

csv_path_entry = tk.Entry(root, textvariable=csv_path_var, width=70, font=("Arial", 12))
csv_path_entry.pack(pady=10)

csv_result_button = tk.Button(root, text="Process CSV", command=process_csv, bg="lightyellow", width=25, font=("Arial", 12))
csv_result_button.pack(pady=10)

# Add a Text Box to display the result
result_text = tk.Text(root, width=90, height=20, font=("Arial", 12), wrap=tk.WORD)
result_text.pack(pady=10)

# Start the main loop
root.mainloop()
