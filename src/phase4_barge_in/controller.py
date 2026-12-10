"""Barge-in state machine and idempotent cancellation controller.

Input: speech-start events during generation/playback.
Output: cancellation signals and acknowledgement timestamps within the target budget.
"""

