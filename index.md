---
layout: default
title: Project 3 - Motion-Reactive LED Wearable for Dance Costumes
---

# Project 3 - Motion-Reactive LED Wearable for Dance Costumes

[Github Repository](https://github.com/Elinoire/ECE-M202A---Motion-Reactive-LED-Wristband-for-Dance-Costumes)

~~

~~Project title, number, team members, and a short plain-language summary.~~

~~Problem, motivation, relevant prior work, and your contribution.~~

~~Technical approach, architecture, and important assumptions.~~

~~Evaluation setup, metrics, comparisons, and experimental conditions.~~

Main results with readable figures/tables and explanations.

~~What worked, what did not, limitations, and conclusions.~~

## Summary
An Arduino Nano 33 BLE Sense Rev2 worn on the wrist streams IMU data, and a classifier that distinguishes different dance moves, and lights an APA102 LED strip in a different color for each chosen movement.

## Team  
Riya Gupta  
Aditi Katragadda  

---

## Problem & Motivation
Traditional costume lighting is typically preprogrammed to a fixed music track or controlled by an operator backstage, making it difficult to remain synchronized when performances involve improvisation, unexpected timing changes, or late beats. This limitation can restrict dancers’ artistic expression and reduce the spontaneity of live performances. Similarly, coordinated concert light displays often depend on operator-controlled systems. To address these challenges, this project aims to develop a self-contained handheld device that automatically recognizes distinct dance movements and triggers corresponding LED colors without requiring an external operator or laptop. The primary design goal is to achieve fast and robust movement classification using an Arduino Nano 33 BLE Sense Rev2, enabling lighting responses that feel immediate and cohesive with the performer’s movements.

## Relevant prior work  

Most productions rely on preprogrammed or operator-triggered lighting, while commercially available LED costumes lack a direct connection to dancers’ movements. Previous projects, such as SparkFun’s LED Dance Harness, the LIGHTness ballet outfit, and a UCSB LED costume project, explore movement-responsive lighting but rely on static orientation thresholds, continuous sensor-to-color mapping, or human operation rather than automatic recognition of distinct movements. Our work addresses this gap by developing an integrated system that automatically classifies dynamic movements using established IMU sensors, random forest classification, and APA102 LED strips.  

- Maker Projects [SparkFun LED daace harness](https://github.com/bboyho/Motion-Controlled-Wearable-LED-Dance-Harness/tree/master)
- [“LIGHTness: Interactive Luminous Ballet Outfit”](https://pdf.core.ac.uk/corefilesystem/pdf/2274/160246167.pdf?se=2026-12-07T01%3A01%3A21Z&sp=r&sv=2026-10-06&sr=b&rscd=inline%3B%20filename%3D%22160246167.pdf%22&rsct=application/pdf&sig=4r3M8579c/0aEVpDyPlihQdl1wQjmI5NRuayZsx8ACs%3D) (Cardoso et al)
- ["Programmable LED Dance Costumes: Designing Embodied Wearable Technology to Enhance Kinesthetic Expression for Dance Performance”](https://dl.acm.org/doi/10.1145/3799825.3818701) (Chattoraj).


## Contributions
The main contribution is an integrated, single-board movement-recognition and lighting system that operates without a laptop during performances. Its robustness is evaluated using leave-one-session-out testing, while prediction smoothing, confidence-based transitions, and early color fading balance lighting stability and response latency. Additionally, a repeatable toolchain streamlines the process from data collection to model deployment.  

| member | main areas |
|---|---|
| Riya Gupta | Software design: the classifier that identifies movements from IMU data (`collect.py`, `train.py`, `export_model.py`) |
| Aditi Katragadda | Hardware design: LED strip, handheld device, portable battery. Collected the training dataset for the current implementation |

## Details

| area | what was done | who |
|---|---|---|
| Classifier | Identifies the movement corresponding to the IMU data | Riya |
| Recording script | `src/train/collect.py` | Riya |
| Training and evaluation | `src/train/train.py` | Riya |
| Model export | `tools/export_model.py` | Riya |
| Hardware | LED strip turns on; wiring; handheld form factor; portable battery (USB power bank) | Aditi |

## Work not used in the final system

- **Riya:** the initial dataset collection and training, done for the original movement set (up/down, left/right, circles, diagonal, still).
- **Aditi:** a Bluetooth implementation, dropped because of latency issues.

---  

# Technical Approach  
## System Overview  

![System Overview](./images/project_architectuure_img.png)  

The system follows a two-stage workflow consisting of offline model development and real-time embedded execution. During development, motion data is recorded and labeled, then used to train and evaluate a random forest classifier in Python. The trained model is exported as a C++ header and uploaded to the Arduino Nano 33 BLE Sense Rev2, allowing the entire system to operate independently during performances without a laptop or external operator. In real time, the onboard IMU samples movement at approximately 89 Hz, and the resulting data is divided into short windows for feature extraction and classification of six distinct movements. Predictions are smoothed over time to reduce flickering before triggering corresponding colors on a 60-LED APA102 strip. The design addresses the microcontroller’s limited memory and processing capabilities, real-time timing requirements, and power constraints by using a computationally efficient classifier and limiting LED brightness. A central design challenge is balancing prediction stability against latency to ensure lighting remains both consistent and responsive to movement.

## Firmware Pipeline  

![Firmware Pipeline](./images/firmware_pipeline.png)  

The firmware uses a 30-sample ring buffer, representing approximately 0.33 seconds of motion, and generates a new prediction every 12 samples (approximately 0.135 seconds). For each window, extracted features are processed by a 50-tree random forest, which outputs the proportion of trees voting for each movement. To prevent flickering caused by fluctuating predictions, soft voting averages these confidence scores over time, and the official movement classification changes only when a new movement clearly leads. A second, faster average controls the LED colors, allowing them to begin fading toward a likely new movement before the official classification changes. This approach balances responsiveness and stability. Simulated playback of recorded movements showed that color changes typically begin within 0.1–0.3 seconds and finish within approximately 0.55 seconds, while the official classification follows about 0.135 seconds later. However, the faster color response occasionally produces incorrect temporary transitions (20% versus 2% for official classifications). *These are simulated best-case results, not measurements from the physical hardware.*

## Features + Model  

Each 30-sample motion window produces 74 features across three groups: per-axis statistics (mean, spread, range, roughness, and energy), motion-shape characteristics (covariance eigenvalues and axis correlations), and gravity-frame features that distinguish vertical and horizontal movement and measure spin. Gravity-frame features reduce sensitivity to device orientation, although they do not guarantee grip independence. A 50-tree random forest with a maximum depth of 12 was selected for its computational efficiency and deployed as plain arrays directly onto the microcontroller without an ML library. To improve robustness to different holding positions, training data is augmented with two randomly rotated copies of each window (up to ±30° yaw and ±15° tilt). This augmentation helps compensate for orientation-dependent features, while leave-one-session-out evaluation measures performance on previously unseen recording sessions.

---  

# Evaluation 

**SUCCESS CRITERIA**  
IMU data can be used to classify movements and assign colors to LEDs with low latency  

Baseline: Simple threshold/rule-based classifier on IMU values (e.g., orientation thresholds).  
Primary metric: Classification accuracy on labeled trials per class  
Dataset: Single Participant, 10 (30 second) recordings for each type of movement
Experimental Conditions: Fixed Stationary Environment  

The primary success criterion for this project is to demonstrate that wearable IMU motion data can accurately classify different dance movements and trigger their corresponding LED colors. System performance will be evaluated based on classification accuracy, with a simple threshold-based, rule-based classifier serving as the baseline for comparison.

The primary evaluation metric is classification accuracy (%), measured by comparing the system's predicted movement labels against the actual labeled movements across testing trials. This metric will indicate how reliably the system distinguishes between different dance movements.

The dataset consists of recordings from a single participant, with 10 recordings per movement type. Each recording is 30 seconds long and contains repeated movements. Testing is conducted in a fixed, stationary environment to maintain consistent conditions and minimize external variables that could influence IMU measurements.

System performance will be compared against the baseline classifier to determine how reliably the approach distinguishes between movements and triggers the correct LED color for each classification. Important limitations include the use of only one participant and controlled testing conditions, which may limit the generalizability of the results to different users and real-world dance environments.

## Major Findings + Supporting Evidence

Under our testing conditions, which used a fixed, stationary background, the system was able to connect movement classifications with different LED color outputs. This demonstrates the core functionality we set out to achieve: creating a motion-reactive wearable that turns physical movement into visual feedback.  
Another important finding is the tradeoff between classification accuracy and responsiveness. We want the LEDs to change as quickly as possible so that the lighting feels synchronized with the dancer. However, making the system respond too quickly can increase the possibility of misclassifying movements.  
On the other hand, allowing more time for the classifier to process movement data may help improve classification reliability, but it can introduce additional latency between the dancer's movement and the LED response.  
This creates an important balance between speed and accuracy. For a dance performance, both matter. Even if the system correctly identifies a movement, the lighting response may not feel synchronized if it happens too late.  

![Original_CM](./images/old_cm.png)  
This is the original confusion matrix for movement classification for still, updown, leftright, and rotate. We had a high accuracy but this system had high latency, measured at 0.56 seconds.

![New_CM](./images/training_cm.png)  
For the new confusion matrix the movements are still, diagonal, sweep, rainbow, push, and roll. As can be seen in the image, accuracy decreased. To adjust for latency we reduced from a 10 window stride to a 5 window stride. While this improved overall latency, accuracy was affected.

![LOSO_Soft_CM](./images/LOSO_Soft_cm.png)  
Using LOSO and soft voting we were able to improve accuracy while also maintaining the lower latency.

![Confused Pairs](./images/confused_pairs.png)  
We also have a table showing the more common misclassification pairs which is a useful tool to understand where the model can be improved.

# Challenges  

## Movement Classes  

One of the main challenges we faced was defining movement categories that the IMU sensor could reliably distinguish. Initially, we used six generic movements: vertical linear motion, horizontal linear motion, Circle_X, Circle_Y, diagonal, and still. However, these movements were too broad and difficult to perform consistently, causing their motion patterns to overlap. As a result, the classifier struggled to distinguish certain movements, particularly diagonal from Circle_Y and horizontal motion from Circle_X.

To overcome this, we redesigned our movement categories around more specific, recognizable dance gestures: Push, Roll, Rainbow, Sweep, Diagonal, and Still. By replacing the vague geometric movements with more intentional gestures, we made the categories easier to perform consistently and easier for the classifier to differentiate.

An additional benefit was that the new movements better aligned with the project's intended use case. Rather than recognizing generic directional motions, the wearable could respond to recognizable dance gestures, with each movement triggering its own corresponding LED color. This made the system more intuitive for performers and created a more natural connection between dance movements and visual feedback.

## Latency  

One of the biggest challenges we faced was balancing classification accuracy with responsiveness. Initially, the system frequently misclassified movements, causing the LED strip to flicker as it switched between colors. Our original movement set achieved approximately 85% accuracy, with around 11 incorrect label changes per minute during steady movement. Although smoothing techniques helped reduce flickering, they also introduced delays in recognizing new movements. We needed to improve prediction stability without making the system feel slow or unresponsive.

To address this, we implemented several improvements:

- **Soft-voting smoothing**: Averaged classification predictions over time to reduce sudden label changes. On the original movement set, this improved accuracy from 85% to 88% and reduced label flips from 11 to 2.9 per minute.
- **Redesigned movement classes**: We changed the original generic movements to six more distinguishable dance gestures: Push, Roll, Rainbow, Sweep, Diagonal, and Still. This allowed us to use shorter observation windows without sacrificing accuracy.
- **Shorter windows and strides**: We reduced the final observation window to 30 samples and set the prediction stride to 0.135 seconds, allowing the system to update its predictions more frequently. We also adjusted the smoothing parameters to maintain stability with the shorter window.
- **LED fading**: We implemented smoother transitions between LED colors so that the strip could begin visually transitioning before the official classification changed, helping make the system feel more responsive.

These improvements produced significant results. Using leave-one-session-out testing across 10 recording sessions, the final classifier achieved 98.7% accuracy on unseen sessions, increasing to 99.9% after smoothing. Label flips during steady movement decreased from 8.1 to just 0.3 per minute. The final system uses a 30-sample observation window and generates a new prediction every 0.135 seconds. In simulation, the LED strip begins changing color approximately 0.33 seconds after a movement starts.

### Takeaway

Overall, our biggest improvement came from redesigning the movement categories to be easier to distinguish, rather than relying entirely on smoothing to correct classification errors. Combined with shorter prediction windows, soft voting, and LED fading, these changes allowed us to achieve a much more accurate, stable, and responsive wearable system.


# Future Works  

Next Steps: More data!  
1. Movement variations: More motion patterns with different people at different speeds
2. ML model utilizing video / sound
3. Whole body motion - not just arms  

Moving forward, one of the next steps is collecting more data to evaluate how well the system generalizes. Our current system provides a foundation, but there are several ways we can expand and improve upon it.  

First, we want to explore more movement variations by collecting data from different people performing a wider range of movements at different speeds. This would help us determine how well our classifier works beyond the movements and participants it was originally trained on.   

Second, we would like to experiment with incorporating video and sound into our machine learning model. Combining multiple forms of input could potentially provide a richer understanding of a dance performance and allow for more dynamic LED responses.  

Third, we want to expand beyond arm movements and explore whole-body motion. Dance involves movement throughout the entire body, so incorporating additional motion data could allow the system to recognize more complex choreography.  


# Conclusion

To wrap up our project, we believe that art and technology go hand-in-hand, and this project is an example of how the two can come together to create new forms of artistic expression.  
At the beginning of this project, we asked ourselves: **Can a handheld microcontroller classify a dancer’s movements using IMU data and drive customizable LED patterns fast enough to feel synchronized with the dancer**?  
Our answer is yes! We successfully brought together motion sensing, machine learning, and LED hardware to create a system that recognizes dance movements and translates them into visual lighting responses.

---

## Midterm Checkpoint

### Final Scope
1. LED strip turns on
2. Collection of training data for specific dance moves (vs. general directions)
3. Classifier correctly identifies movement corresponding to IMU data

### Minimum Deliverable
A system that can be used during dance and other art performances, that synchronizes the colors of a LED light strip to specific movements.

### Evaluation Plan
1. Baseline: Simple threshold/rule-based classifier on IMU values
2. Primary metric: Classification accuracy on labeled trials per class, plus LED response latency (ms).
3. Stress condition: Faster or noisier movement.

### Response to Feedback from Midterm Checkpoint
**1. When doing continuous dance moves, how is the model classification accuracy, especially considering the 0.56s delay?**

We are working to improve our latency and have decided to work on specific dance moves for lighting changes, so the changes will not happen for every step in the dance.

**2. Consider implementing an overlapping sliding window with a 5-to-10 sample stride and check latency versus accuracy:**

We already use  a sliding window with a 10 sample stride, but this could be further reduced to a 5 window stride. For the question of latency we will try training on transitions, lower delay to confirm, use smaller windows, etc. We are actively working on tuning our accuracy vs. latency. One change that has already been made is to preemptively drop the use of Bluetooth for the project as the data transmission for IMU data was 0.5s, and we expect similar timings for other data transmission.


### Documentation
[Midterm Checkpoint Slides](https://docs.google.com/presentation/d/1O7Qg9AKKq4t3O7V1BodWmiS7-Hkh3Znb/edit?slide=id.p1#slide=id.p1)

[Final Presentation Slides](https://docs.google.com/presentation/d/1ha_vdi5lJoanm-hJcaPtSG6b7zHPxYzBEkBkwhTCavs/edit?slide=id.h40313979e34f063_0_27#slide=id.h40313979e34f063_0_27)

