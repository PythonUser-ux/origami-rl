"""RL environment: wraps the game engine in the standard reset()/step() interface.

It converts game state into numeric observations, maps action numbers to game
moves, provides the legal-action mask, and hands out rewards.
"""
