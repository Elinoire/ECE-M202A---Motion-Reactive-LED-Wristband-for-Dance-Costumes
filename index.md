---
layout: default
title: Project 3 - Motion-Reactive LED Wearable for Dance Costumes
---

# Project 3 - Motion-Reactive LED Wearable for Dance Costumes

## Summary
An Arduino Nano 33 BLE Sense Rev2 worn on the wrist streams IMU data, and a classifier that distinguishes different dance moves, and lights an APA102 LED strip in a different color for each chosen movement.

## Team
Riya Gupta

Aditi Katragadda

## Problem & Motivation

## Relevant prior work

## Contributions
Project title, number, team members, and a short plain-language summary.

Problem, motivation, relevant prior work, and your contribution.

Technical approach, architecture, and important assumptions.

Evaluation setup, metrics, comparisons, and experimental conditions.

Main results with readable figures/tables and explanations.

What worked, what did not, limitations, and conclusions.

## Contributions   
### Riya  
Software Design  

Classifier correctly identifies movement corresponding to IMU data implementation
    
        * collect.py
        
        * train.py
        
        * export_model.py
        
Not used:

Initial dataset collection and training


### Aditi

Hardware Design

    -LED strip turns on
    
    -Design is wearable
    
        +Handheld device
        
        +Portable battery
        
Current implementation training dataset collection

Not used:

Bluetooth implementation due to latency issues, transmitting IMU readings



[Github Repository](https://github.com/Elinoire/ECE-M202A---Motion-Reactive-LED-Wristband-for-Dance-Costumes)


## Final Scope
1. LED strip turns on
2. Collection of training data for specific dance moves (vs. general directions)
3. Classifier correctly identifies movement corresponding to IMU data

## Minimum Deliverable
A system that can be used during dance and other art performances, that synchronizes the colors of a LED light strip to specific movements.

## Evaluation Plan
1. Baseline: Simple threshold/rule-based classifier on IMU values
2. Primary metric: Classification accuracy on labeled trials per class, plus LED response latency (ms).
3. Stress condition: Faster or noisier movement.

## Response to Feedback
**1. When doing continuous dance moves, how is the model classification accuracy, especially considering the 0.56s delay?**

We are working to improve our latency and have decided to work on specific dance moves for lighting changes, so the changes will not happen for every step in the dance.

**2. Consider implementing an overlapping sliding window with a 5-to-10 sample stride and check latency versus accuracy:**

We already use  a sliding window with a 10 sample stride, but this could be further reduced to a 5 window stride. For the question of latency we will try training on transitions, lower delay to confirm, use smaller windows, etc. We are actively working on tuning our accuracy vs. latency. One change that has already been made is to preemptively drop the use of Bluetooth for the project as the data transmission for IMU data was 0.5s, and we expect similar timings for other data transmission.


### Documentation
[Midterm Checkpoint Slides](https://docs.google.com/presentation/d/1O7Qg9AKKq4t3O7V1BodWmiS7-Hkh3Znb/edit?slide=id.p1#slide=id.p1)

[Final Presentation Slides](https://docs.google.com/presentation/d/1ha_vdi5lJoanm-hJcaPtSG6b7zHPxYzBEkBkwhTCavs/edit?slide=id.h40313979e34f063_0_27#slide=id.h40313979e34f063_0_27)

