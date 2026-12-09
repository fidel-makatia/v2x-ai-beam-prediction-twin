**At 29 m/s, the best 5G/6G beam is already wrong by the time you react.** 🚗📡

I built a ray-traced digital twin of I-5 through downtown San Diego, with overpasses, urban canyon and SUMO traffic
with trucks. Then I trained a small AI model to predict a car's best 28 GHz beam before it's needed.

Tested on roadside units the model never saw:
1️⃣ 300 ms ahead, it picks the best beam **71.8 %** of the time, vs 42.8 % for reacting to the last report and
67.4 % for pure geometry.
2️⃣ Beam loss drops from **3.0 dB to 1.0 dB**. With 3 beams measured, it's 0.2 dB.
3️⃣ It flags upcoming truck blockages with an **AUC of 0.89**.
4️⃣ Trained on normal traffic and tested with 25 % trucks, it still scores 70.4 %.

What made it work: scoring a short list of candidate beams with index-free features. A plain beam-index
classifier collapses on new roadside units.

Honest limits: at 500 ms it barely beats geometry, and vehicles are modelled as metal boxes.

⚠️ Simulation only: ray-traced from OpenStreetMap buildings with SUMO traffic. No drive tests, no real vehicles, and
no agency, carmaker or operator involved.

Code, video and all parameters: [repo link]

#6G #V2X #mmWave #BeamManagement #DigitalTwin #NVIDIA #Sionna #AI #ConnectedVehicles #SanDiego
