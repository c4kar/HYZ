# Artificial Intelligence in Aviation Competition

## Questions & Answers (Grouped)

# Introduction / Opening

The meeting was held so that the Cezeri team could answer the questions collected in advance from competitors via a form. Questions were also taken from the chat during the presentation. Because there were English-language questions as well, the questions and answers will be shared as a document after the meeting.

# Task 3 — Reference Object Detection (new task)

### Q: How will the reference images be delivered?

**A:** You will see the template in the team connection interface that shared on Github. Just like fetching a frame, at the start of the competition the reference images (reference_1.webp, reference_2.webp…) will be downloaded to your computer.

### Q: In the simulation, are the references provided before or during the session?

**A:** During the session; they will be fetched from the request line once the session starts.

### Q: What is the data format and reference-ID matching? Scene-based or object-based?

**A:** Object-based. Only a cropped image containing the relevant object is provided. There is a single reference object per frame, and they all share the same ID.

### Q: Will there be a fixed number of reference objects?

**A:** No. It could be 5-6, or 15-16. You will learn this during the competition.

### Q: How many images will be given per object?

**A:** A single image per object. There will not be more than one reference object within a frame. (E.g., in a 2000-frame competition, reference 1 may be sought between frames 100-300 and another reference between 500-550; in each interval only that reference is sought.) **Q: Within a session, can reference images be given mixed across different modalities?** **A:** Yes. A reference given within an RGB stream may have been shot with a thermal camera. However, only a single reference is sought at any one time.

### Q: Can the matching be cross-modal (e.g., RGB reference, thermal scene)?

**A:** Yes. The reference may be a satellite image, a ground-level image, or even a Google Street View image. There is no restriction on this.

### Q: Can the video stream change modality within a session?

**A:** No. If it starts as RGB it stays RGB until the end; there is no switch to thermal.

### Q: In thermal sessions, are references in a separate thermal folder or together with RGB?

**A:** There will be a single reference folder.

### Q: Are thermal images single-channel grayscale or in colorized format?

**A:** Grayscale, provided in RGB 3-channel format, but the three channels will have the same value as each other.

### Q: Should the thermal model be trained separately? Should all three tasks run on thermal?

**A:** It is the competitor's decision. You may use a separate model, or run everything with a single model.

### Q: In thermal, text is not visible, so UAP distinction is nearly impossible.

**A:** Even if the text is not clearly visible / nearly impossible, you are still expected to submit the result. That is the difficulty of the task, and it is what will put some teams ahead.

### Q: Are references only stationary objects, or can they be moving?

**A:** They can be both stationary and moving, with no distinction. Unlike Task 1, no moving/stationary indication is requested for the reference; only a bounding box is requested.

### Q: Will the reference images be the actual images of the objects in the video?

**A:** They may be from the external environment / satellite / our own camera. They may come from different angles, with no standard size; they may be very small in pixels, or fill 80-90% of the frame.

### Q: Is the reference object category limited to the categories in the training data?

**A:** No. The shared sample images were only scenario examples. No training on image matching is expected; the task is to find, in the video, an image you see for the first time.

### Q: What is the mAP / IoU value? Who computes the IoU?

**A:** mAP is computed with IoU 0.5. Ground-truth bounding boxes are not shared; the IoU calculation is done by the server / evaluation team.

**Q: When the reference is not in the stream, which is more penalized: sending a wrong match or** **sending no result at all?** **A:** Since false positives are penalized, sending a wrong match is more negative.

### Q: If Task 3 is included, will a server-communication document be provided?

**A:** The team connection interface has updated on GitHub in a form integrated with Task 3. The server will be left open for testing one week before the competition.

**Q: In Task 3, is a single static image given, or a video stream? Are the camera angles fixed?** **A:** A single static image is given, and it must be found within a certain frame interval. (E.g., even if 100-200 is requested, the object may appear only between 150-160.) There is no angle restriction; it may be from any visible angle.

### Q: Will the reference object's background be removed?

**A:** It will not be removed. It will be cropped as tightly as possible, but the natural background will be preserved (not a white PNG). It may contain the background from a photo we took, or the ground in a satellite image.

### Q: Will multiple images be given for the same reference object?

**A:** No. What was given before were only examples. A single image will be given per reference.

### Q: Will the reference intervals overlap (e.g., 100-200 and 150-250)?

**A:** There will be no overlap. Completely separate intervals are requested; only one reference is sought within the same interval.

### Q: In Task 3, must the object be exactly the same?

**A:** Yes. The exact object given must be found; even if there is another similar car, the given car must be found.

### Q: Can manual labeling be done in Task 3 (in the online competition)?

**A:** After the results come in, there is both an internal review mechanism and an expectation that finalist candidates share their code and model files.

# <u>Task 1 — Vehicle / Person / Landing-Area Detection</u>

### Q: What is the labeling rule for non-motorized attachments (trailers, semi-trailers, agricultural implements)?

**A:** When attached to a motorized vehicle, the whole thing is labeled as a vehicle. A trailer/semi-trailer/agricultural implement parked on its own is not counted as a vehicle.

### Q: Is there a minimum visibility ratio for partially visible objects?

**A:** No; if it is visible even in the slightest, it is expected to be detected.

### Q: Are landing areas defined only by the blue/red flags in the sample videos?

**A:** For 2026, red-blue tarps are valid; you can train with these. A change was made this year.

### Q: For objects that cannot be detected in UAP/landing areas, should we build an anomaly-detection

### mechanism? Is it related to Task 3?

**A:** It has nothing to do with Task 3. You can build an image-processing-based control mechanism, or train your model accordingly. The decision is yours.

### Q: Is the moving/stationary status checked once every 10 frames?

**A:** It is checked on every frame; a result is expected from every frame. The first 10 frames are not evaluated (because teams that process frames in batches may not be able to produce results from the first frames).

### Q: If results are sent separately for each frame, how is motion determined?

**A:** Since you fetch the frames yourself, you also have the previous frames; you can produce results by processing them together.

# <u>Task 2 — Visual Odometry / Position Estimation</u>

### Q: Will the video and the telemetry/altitude data be fully synchronized?

**A:** They will be provided synchronized. Whenever a status value is 0, the server sends a none value.

### Q: What X, Y, Z values will be sent during a GPS outage?

**A:** Absolute position relative to the first frame is requested.

### Q: On average, how many seconds do GPS-outage scenarios last?

**A:** In the first 450 frames, head_status = 1 and ground truth is provided. After that it is cut off; no information may come until the end of the competition, or it may arrive intermittently (every 50- 100 frames). You are not informed in advance; you read it from the health_status value.

### Q: Is Sim3 used in the position estimation?

**A:** No, Sim3 is not used. A direct RMSE comparison is made; the competitor performs the scaling and alignment. (If you submit without doing this, your error rate will likely be very high.)

### Q: Is there an upper limit on the aircraft's maneuvering characteristics?

**A:** As stated in the specification; in general it will be similar to the 2026 sample data. The camera looks straight down at the ground; momentary angle changes may occur, but there will be no absurd changes.

### Q: Will an additional CSV containing the GPS values be shared?

**A:** No. The GPS values will be obtained by sending requests during the competition.

### Q: What does the origin coordinate system reference?

**A:** The center of the drone. It can be derived from the first 450 frames.

### Q: How is the score conversion from RMSE done?

**A:** The goal is to achieve the lowest RMSE score. The score-conversion formula is not shared.

### Q: Will the calibration parameters be given before the competition?

**A:** They have already been shared (Google Drive — for thermal, RGB 1080P and RGB 4K cameras). The images will come from the same camera.

### Q: Will there be a loop-closure situation?

**A:** It is not shared; it may or may not occur.

*Diagram explanation (scale/orientation/translation): The first 450 frames are the calibration phase in*

*which ground truth is provided. You perform visual odometry from the monocular camera; in this phase* *you compute the scale, orientation, and translation. Because the camera plane and the world (XYZ) plane* *are different, even if you track the trajectory correctly, the error will be large if the scale is wrong. After* *ground truth is cut off, you submit results using the computed scale/orientation/translation values. If* *ground truth comes again, the accumulated drift can be reset and the scale recomputed.*

# <u>General / Logistics / Evaluation</u>

### Q: Will the simulation cover all of Tasks 1-2-3?

**A:** Yes, it covers all of them. Same concept as the main session; just the online version.

**Q: What level are we expected to be at in the simulation? Must the model be completely ready?** **A:** As in the main session, you must be able to perform all tasks; the whole system must be ready.

### Q: Is there a hardware / model-size / parameter-count restriction?

**A:** No. The only restriction is total competition time. As long as you can send all results within that time, there is no limit on hardware, model size, or parameter count.

### Q: Does real-time operation on an embedded system earn extra points?

**A:** It has no direct effect on scoring. However, in the main session there are additional awards such as the innovative-approach / software award; teams focusing on Edge AI may win these kinds of awards.

### Q: Can we participate in different sessions with different models?

**A:** Yes. There is no fixed-model requirement.

### Q: Can an external dataset / open-source VLM be used?

**A:** Yes, no restriction. However, there will be no internet connection in the main session; the system must work offline.

### Q: Is there an average upper limit of 1.6 seconds per frame?

**A:** No. There is only a time restriction for the total competition; there is no average upper limit per frame.

### Q: What should we do if we detect a corrupt / missing frame?

**A:** You can send an empty JSON and skip it. However, once you have sent a result for a frame, you cannot send another.

### Q: What about network latency, dropped connection, or timeout?

**A:** If it is caused by us, additional time may be added in your favor. Still, it is important to participate from a location with a stable connection.

**Q: Is one-way memory (looking only at past frames) accepted? Can a default of 0 be sent for the first** **frame?** **A:** You can send null for the first 10 values; these are not evaluated.

### Q: How is scoring between accuracy and FPS?

**A:** Accuracy is what matters. There is no threshold value for FPS; finishing the entire competition within the stated time is sufficient.

### Q: Will we be able to see our performance during the server test?

**A:** No. You only test that you can receive data and send results; you cannot see your performance/results. The server will be reset periodically.

### Q: Will the meeting recording be shared?

**A:** Yes, it will be shared via email after the meeting.

### Q: Will the simulation use thermal or RGB images?

**A:** It will be shared before the simulation; it is not yet decided. There will be a single session, and the modality will be communicated before the session starts.

### Q: Can two separate computers be used at the same time?

**A:** The result is sent from a single computer; a route can be followed to share a different GPU. However, two separate systems cannot connect under the same team name.

### Q: Will there be a problem connecting to the server from outside Turkey?

**A:** It will be passed to the technical team and we will get back to you. **Q: We get an "already submitted" warning when sending results.** **A:** Submitted results are deleted every day; enough time will be left for testing, and they can be deleted more frequently if needed.

### Q: Does the simulation platform support Docker?

**A:** You will be given an API interface. Even if you run inside Docker, you can communicate locally; there is no problem.

### Q: Can Colab be used?

**A:** It can be used in the online competition, but there will definitely be no internet connection in the main session.

### Q: What if there is a change in the specification?

**A:** You will be notified in advance. Minor announcements are also relayed.

### Q: Were thermal images provided last year?

**A:** Images shot with a thermal camera were provided (in 3-channel format).

### Q: Are all frames in the sample data valid/healthy?

**A:** Yes, all of the shared data is valid. You can treat the first 450 frames as valid and test your own evaluation against them.

### Q: Does finishing earliest earn more points?

**A:** No. Finishing time has no effect on scoring.

# <u>Sources / Links (shown in the meeting)</u>

- TEKNOFEST page → Artificial Intelligence in Aviation competition → Competition Specification (General + Technical specification)
- GitHub: havacilikta-yapay-zeka-yarismasi
- Google Drive: Sample training videos (THZ2026 Sample Dataset) + camera calibration parameters (thermal, RGB 1080P, RGB 4K)
- Google Groups: Q&A group
