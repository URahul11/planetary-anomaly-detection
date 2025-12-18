import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

print("🚀 MARS ANOMALY DETECTOR - FIXED VERSION 🚀")

base_dir = os.getcwd()
labels_file = os.path.join(base_dir, "nasa-anomaly-detection-dataset-smap-msl", "labeled_anomalies.csv")
df_labels = pd.read_csv(labels_file)

def create_graph(filename, name):
    path = os.path.join(base_dir, "nasa-anomaly-detection-dataset-smap-msl", "data", "data", "train", filename)
    if not os.path.exists(path):
        print(f"❌ File {filename} not found! Check the folder.")
        return
    
    data = np.load(path)
    print(f"✅ Loaded {name} - Shape: {data.shape}")
    
    # Get anomaly boxes
    row = df_labels[df_labels['chan_id'] == name]
    if row.empty:
        print(f"❌ No labels for {name}")
        return
    boxes = eval(row['anomaly_sequences'].iloc[0])
    full_len = row['num_values'].iloc[0]
    scale = data.shape[0] / full_len
    boxes = [[int(s*scale), int(e*scale)] for s, e in boxes]
    
    # Pick best channel (most variation)
    best_ch = 0
    best_var = 0
    for ch in range(data.shape[1]):
        var = np.std(data[:, ch])
        if var > best_var:
            best_var = var
            best_ch = ch
    
    values = data[:, best_ch]
    time = np.arange(len(values))
    
    # Create graph
    fig, ax = plt.subplots(figsize=(16, 7))
    ax.plot(time, values, 'b-', linewidth=1.5, label=f'Sensor {best_ch}')
    
    for i, (s, e) in enumerate(boxes):
        ax.axvspan(s, e, color='red', alpha=0.3, label='Anomaly' if i==0 else "")
    
    ax.set_title(f'Mars {name} Sensor Data', fontsize=20)
    ax.set_xlabel('Time Points')
    ax.set_ylabel('Sensor Value')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Save with SIMPLE NAME
    pic_name = f"{name}_graph.png"
    plt.savefig(pic_name, dpi=300, bbox_inches='tight')
    print(f"🖼️ SAVED: {pic_name}")
    plt.show()

# RUN BOTH
create_graph("M-1.npy", "M-1")
create_graph("T-1.npy", "T-1")

print("\n🎉 DONE! Check your folder for M-1_graph.png and T-1_graph.png")