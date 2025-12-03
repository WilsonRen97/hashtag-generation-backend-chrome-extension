import pickle

with open('hashtags.pkl', 'rb') as f:
    hashtags = pickle.load(f)
    # find all text that has food in it
    food_hashtags = [tag for tag in hashtags if 'food' in tag.lower()]
    print(f'Found {len(food_hashtags)} hashtags with "food":')
    for tag in food_hashtags:
        print(tag)
