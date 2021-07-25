Neural network models are getting better and better everyday with the rapid growth in the computation power of the modern computers. The area of deep learning is not just limited to computer science or image recognition alone but also in a wide variety of fields ranging from medical imaging to legal system. With such application, one might expect high precision machine learning models to be applicable in those areas. For example, consider medical imaging where we can apply deep learning models to recognise if the given x-ray image has a fractured bone. In real time, no doctor / patient would want a faulty report. Hence, a high precision is needed in these areas for the getting a good outcome.

As second and effective application, we can consider deep learning application for self-driving cars. Who would want to sit in car that is equipped with a faulty or low precision model. To make things even more disturbing, even a small error could cause a devastating effect in these applications. 

So, it is not just about precision!! 
To get a good outcome, the following questions must be answered:
1. how the system is predicting?
2. What caused the system to make its prediction?
3. Does the system look for what we are looking for in an image?
4. Does it consider an important factor or is it looking for merely unnecessary information?

With proper answers to these question, one can improve either the model or the corresponding data-set improvements to train a model for the expected behaviour.
The key lies in the growing area of deep learning - **Feature Visualization**. The technique of feature visualization is increasingly used to make a model understandable by humans. The feature visualization by optimization techniques helps us to create an image from scratch that could excite a given layer to a maximum level. We can understand what that particular channel or layer is looking for in an image. 
Say for example, if a model is trained to classify an image as a human or a cat, a particular layer might be excited heavily for fur. So this layer might be interested for an image with fur and it might help the system to classify an image as a Cat. So, if we provide an image with a Cat with a lot of fur, a high activation output from this layer would help the system to make correct classification. Similarly, a particular layer might be interested in the images with fingers/hands/legs (to name few in particular) to classify them as humans.

The interpretability of these channels and layers are very much important for us to understand how the system is working and what it is looking for in the provided image.

How to create feature visualize images?
This could be the next big question!! For given neuron/channel/layer, feature visualization by optimization greatly helps us in generating images from scratch. Remember that the idea is to maximize the output of the given layer/channel/neuron. To keep things simple, we will consider channel feature visualization in the rest of this wiki. 
1. The first step is to generate a random image and feed it to the model.
2. The activation output of all neurons in the particular channel will be considered as error of all those units in the back-propagation.
3. The final step is to proceed with the back-propagation till the input layer. Usually, we will ignore the error of the input units but in feature visualization, we will update the input units based on the errors of it.
After repeating the above steps for few iterations, we can see an image that contains few properties of any of the output images.

# Feature visualization in this project:
## Feature visualization - Layer and channel wise:

