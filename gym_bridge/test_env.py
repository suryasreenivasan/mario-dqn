import gym_super_mario_bros 
from nes_py.wrappers import JoypadSpace 
ACTIONS = [['right'],['right','A'],['right','B'],['right','A','B'],['A'],['left'],[]] 
env = JoypadSpace(gym_super_mario_bros.make('SuperMarioBros-v0'), ACTIONS) 
env.reset() 
result = env.step(0) 
print('num values:', len(result)) 
print('types:', [type(x).__name__ for x in result]) 
