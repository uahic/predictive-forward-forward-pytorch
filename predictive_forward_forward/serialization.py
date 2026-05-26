import pickle

def serialize(fname, object): ## object "saving" routine
    fd = open(fname, 'wb')
    pickle.dump(object, fd)
    fd.close()

def deserialize(fname): ## object "loading" routine
    fd = open(fname, 'rb')
    object = pickle.load( fd )
    fd.close()
    return object
