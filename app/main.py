# Pseudo-code for your Thesis System
import nap_grid_axes

# 1. Load Models
detector = load_model("yolo_side_face_detector.pt")
classifier = load_model("port_status_classifier.pt")
intrinsics = nap_grid_axes.CameraIntrinsics.from_npz_or_yaml("calib.npz")

# 2. Iteration Loop
while True:
    frame = camera.read()
    
    # Step A: Automatic Localization
    # The detector returns the 4 corners of the side face
    side_points = detector.predict(frame) 
    
    if side_points:
        # Step B: Geometric Reconstruction (using the updated function)
        overlay, port_data, pose = nap_grid_axes.overlay_ports_from_side(
            frame, intrinsics.K, intrinsics.dist, side_points=side_points
        )
        
        # Step C: Status Identification
        for port in port_data:
            # Extract the ROI using the bbox_2d we just added
            x, y, w, h = port['bbox_2d']
            roi = frame[y:y+h, x:x+w]
            
            # Classify status
            status = classifier.predict(roi) # e.g., "Occupied"
            
            # Update the global 3D map
            global_map.update(port['label'], status)
