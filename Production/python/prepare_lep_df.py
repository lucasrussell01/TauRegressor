import uproot
import yaml
import os
import argparse
from coordinate_conversions import ConvertToPolar, ConvertToOrthonormalNRK

if __name__ == "__main__":


    argparser = argparse.ArgumentParser()

    argparser.add_argument('--config', '-c', help='path to the configuration file', type=str, default='Production/config/LEP_config.yaml'   )
    argparser.add_argument('--use_polar', help='whether to use polar coordinates for inputs and outputs', action='store_true')
    argparser.add_argument('--use_onorm' , help='whether to use orthonormal basis for inputs', action='store_true')
    args = argparser.parse_args()

    config_file = args.config
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)

    print("Preparing dataframe...")
    if not os.path.exists(config['output_dir']):
        os.makedirs(config['output_dir'])

    for key, input_file_name in config['input_files'].items():
        tree = uproot.open(input_file_name)['new_tree']
        # print(f">> Opened tree in file {input_file_name}")

        df = tree.arrays(config['variables'], library="pd")

        # select only DM 0 and 1
        df = df[(df['taup_npi'] == 1) & (df['taup_npizero'] < 2)]
        df = df[(df['taun_npi'] == 1) & (df['taun_npizero'] < 2)]

        # now we add a DM float which is 0 or 1 depending on whether tau is pi or pipizero
        df['taup_haspizero'] = (df['taup_npizero'] > 0).astype(float)
        df['taun_haspizero'] = (df['taun_npizero'] > 0).astype(float)
        df = df.drop(columns=['taup_npi', 'taup_npizero', 'taun_npi', 'taun_npizero'])  # delete the pi and pi0 columns

        # also apply a reco_mass cut to select events close to the Z pole with little boost
        df = df[(df['reco_mass'] > 91)]
        df = df.drop(columns=['reco_mass'])  # now remove the reco_mass column

        # compute the d_min vector by subtracting the 2 impact parameters
        df['dmin_x'] = df['reco_taup_pi1_ipx'] - df['reco_taun_pi1_ipx']
        df['dmin_y'] = df['reco_taup_pi1_ipy'] - df['reco_taun_pi1_ipy']
        df['dmin_z'] = df['reco_taup_pi1_ipz'] - df['reco_taun_pi1_ipz']  

        if args.use_polar:  # option to convert to polar coordinates

            # convert outputs
            df = ConvertToPolar(df, 'taup_nu_p')
            df = ConvertToPolar(df, 'taun_nu_p')

            ## uncomment to convert inputs as well
            #df = ConvertToPolar(df, 'reco_taup_pi1_p')
            #df = ConvertToPolar(df, 'reco_taup_pizero1_p')
            #df = ConvertToPolar(df, 'reco_taun_pi1_p')
            #df = ConvertToPolar(df, 'reco_taun_pizero1_p')
            #df = ConvertToPolar(df, 'reco_taup_nu_p')
            #df = ConvertToPolar(df, 'reco_taun_nu_p ')
            #df = ConvertToPolar(df, 'reco_alt_taup_nu_p')
            #df = ConvertToPolar(df, 'reco_alt_taun_nu_p')
            #df = ConvertToPolar(df, 'reco_taup_pi1_ip')
            #df = ConvertToPolar(df, 'reco_taun_pi1_ip')
            #df = ConvertToPolar(df, 'dmin_')

            df.to_parquet(os.path.join(config['output_dir'], f'ditau_nu_regression_{key}_polar_dataframe.parquet'))

        elif args.use_onorm:  # option to convert to orthonormal basis

            # convert outputs
            df = ConvertToOrthonormalNRK(
                df,
                prefix_to_convert='taup_nu_',
                pi_prefix='reco_taup_pi1_',
                pi0_prefix='reco_taup_pizero1_',
                out_prefix=None,
                drop_xyz=False,
                keep_basis=True,
            )
            df = ConvertToOrthonormalNRK(
                df,
                prefix_to_convert='taun_nu_',
                pi_prefix='reco_taun_pi1_',
                pi0_prefix='reco_taun_pizero1_',
                out_prefix=None,
                drop_xyz=False,
                keep_basis=True,
            )

            df.to_parquet(os.path.join(config['output_dir'], f'ditau_nu_regression_{key}_onorm_dataframe.parquet'))

        else:  # no conversion
            df.to_parquet(os.path.join(config['output_dir'], f'ditau_nu_regression_{key}_dataframe.parquet'))

        print(f"Dataframe {key} prepared and saved.")