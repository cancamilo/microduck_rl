"""Features a task composes: sensors, observations, domain randomization, guards.

Each function adds (or edits) terms in the cfg it is given. Terms are added one
function at a time because the ORDER of events and rewards changes the random
numbers, and tasks have historically added them in different orders.
"""
