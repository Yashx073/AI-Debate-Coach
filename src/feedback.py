def generate_feedback(nlp_stats, voice_stats=None, posture_stats=None):
    """Suggest a rehearsal exercise only when the associated measurement exists."""
    tips = []
    wpm = nlp_stats.get("wpm")
    if wpm is not None and wpm < 110:
        tips.append(
            "Rehearse the opening twice. On the second pass, shorten the gaps inside each sentence."
        )
    elif wpm is not None and wpm > 170:
        tips.append("Pause for one beat after each claim so listeners can follow the evidence.")

    fillers = nlp_stats.get("fillers", {})
    if fillers:
        word = max(fillers, key=fillers.get)
        tips.append(
            f"Read the sentences containing “{word}” aloud. Where it adds no meaning, try a silent pause."
        )

    variation = (voice_stats or {}).get("pitch", {}).get("std")
    if variation is not None and variation < 20:
        tips.append(
            "Choose one word in your main claim to emphasize, then record it again and listen for the change in pitch."
        )

    visible = (posture_stats or {}).get("facing_camera_ratio")
    if visible is not None and visible < 0.5:
        tips.append(
            "A face was visible in fewer than half the sampled frames. Check the camera angle and lighting for your next take."
        )

    if not tips:
        tips.append(
            "Record a second take with a pause between your claim and its strongest piece of evidence. Compare the two deliveries."
        )
    return tips
