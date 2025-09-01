class Path(object):
    @staticmethod
    def db_dir(database):
        if database == 'chalearn':
            # folder that contains class labels
            root_dir = '../../../gpu-data2/vvas/c3d_data'

            # Save preprocess data into output_dir
            output_dir = '/gpu-data2/vvas/dout'
            return root_dir, output_dir
        else:
            print('Database {} not available.'.format(database))
            raise NotImplementedError

    @staticmethod
    def model_dir():
        return 'c3d-pretrained.pth'
